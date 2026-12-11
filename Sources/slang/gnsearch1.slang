// CudaMAnalyseP: the hierarchical block search of one frame pair in one dispatch per level (blocks 16x16,
// overlap 8, or 32x32 with overlap 16 or 8: the _b / _bc kernels, one wave per block on every level; pel 1, 2 or 4,
// luma or luma + chroma: the _c kernels). Host side: Sources/cuda/mvcuda_gnsearch1_slang.cu.
// pel 2 (MAnalyse's meaning): level 0's vectors, limits, predictors, global vector and search radii (pelsearch, badrange)
// are in half samples, its lambda is lambda / 4; level 0 then runs one wave per block (k_g1_plain_p2: the block's own
// candidates, no tile union) and reads the reference's half-sample planes of the super clip; the coarser levels are
// pel 1 as in MAnalyse. pel 4 likewise in quarter samples (lambda / 16, k_g1_plain_p4, 16 sub-sample planes).
//
// Pictures: the levels of the super clip itself (MSuper / CudaMSuper: its reduction filter, padding and level sizes),
// level k of the source and of the reference frame read in place from their padded planes (row stride ew, hpad / vpad
// samples of padding around the picture). 8-bit supers are read as bytes, 9..16-bit supers as 16-bit words; both are
// widened to 16-bit lanes in registers, so the SADs are in the clip's sample units. Vectors are limited as MAnalyse
// limits them (the block may reach hpad >> level / vpad >> level samples into the padding), so every sample a block
// uses lies in its plane; reads for positions no block uses are clamped to the plane (their values are never used).
//
// Per level, coarsest first, each level reads the vectors of the level above from the payload:
//   coarsest level (k_g1_top): one group per block, the level's search around zero; when the levels parameter leaves
//     out the pyramid's coarsest levels, then a few neighbour passes (k_g1_nbr, see there)
//   small levels (k_g1_plain): one wave per block: the candidates (2 x the vector of the parent block and of its 4
//     neighbours, zero, the global vector), then the level's search around the best
//   large levels and level 0 (k_g1_cells*): tiles of 8x8 blocks per group: the union of the tile's candidates (the UP
//     most frequent) measured once on shared 8x8 cells (a 16x16 block is 2x2 cells), then the level's search per block
//   optional (host switch, off by default): after each level below the coarsest, a few refinement passes with the same
//     level's neighbour vectors as candidates (k_g1_fnbr, see there)
// The search of a level around its best candidate, as MAnalyse's (search / pelsearch at level 0, search_coarse /
// searchparam at the coarser levels), radius rad:
//   type 3 (exhaustive): every position of the +-rad box around the best candidate (a fixed centre)
//   type 4 (hexagon, x264's hex2 as MAnalyse): rad > 1: the 6 points of the radius-2 hexagon; if one is better, move
//     there and test the 3 new points of the hexagon in the direction of the move, at most rad / 2 - 1 more moves;
//     then (any rad) the 8 neighbours of the best (the square refine). rad 1 is the +-1 box, as type 3.
//   type 5 (UMH, x264's uneven multi-hexagon as MAnalyse): the uneven cross and the big hexagon rings of radius rad
//     around the best candidate (a fixed centre, all positions independent), then type 4 from the best of them.
//   type 6 / 7 (horizontal / vertical): the positions +-1 .. +-rad along x / y around the best candidate (fixed centre).
//   type 0 (one-time), 1 (n-step), 2 (logarithmic / diamond): step searches as MAnalyse's; every step tests up to 8
//     positions around the best vector so far and the next step follows from whether it improved (a strictly lower
//     cost) and where the best moved (ps_init / ps_off / ps_next). type 0: for len = rad, rad / 2 .. 1: +-len along x,
//     then on along the better side while it improves; the same along y. type 1: for len = rad .. 1 the 8 neighbours
//     at distance len. type 2: for len = rad, rad / 2 .. 1 the diamond walk of MAnalyse's DiamondSearch.
//   The walk of a block depends only on its own costs; k_g1_cells (+-1) and k_g1_cells_b2 (+-2 exhaustive) are the
//   fixed-radius forms, k_g1_cells_g takes any radius and every type.
// After level 0, the bad-block rescue (badrange != 0): k_g1_bsel lists the blocks whose SAD exceeds badSAD, with
// MAnalyse's soft limit (the threshold rises by badSAD / 16 per block rescued before, in MAnalyse's scan order),
// k_g1_bres searches each listed block again (badrange > 0: the UMH search of radius badrange around zero, < 0: the
// expanding exhaustive search around zero, ring by ring until the SAD falls below a quarter of the SAD found before).
// Cost of a vector (cost_key): the candidate cost rules of MAnalyse (PlaneOfBlocks), see the comment there. The keys
// hold the cost and the vector code, so every minimum is unique and independent of the evaluation order.
// Global vector of a level: the most frequent vector within +-GR of its blocks (ties: smaller |vx| + |vy|, then smaller
// vy, then smaller vx), counted with 32-bit atomics into a histogram and one packed maximum, both order-free.
// No grid-wide synchronisation and no waits on other groups: every dependency is a dispatch boundary.

import mvc_common;
import mvc_search;

// Value uses of the body parameters W16 / CH / C4 / DCT in the functions of the one-wave-per-block search (V_*).
// MVG_G1_SPEC (a second compile of this file, only for the general entry points k_g1_plain_g*): they read run-time
// values instead, so one general entry point per pel and block layout serves every combination. SPIR-V: specialization
// constants (the driver removes the paths they switch off when it makes the pipeline). CUDA: bits 4..7 of G1Args fopt,
// copied into g1_rt by the entry point; the host sets them from the launched name. The generic arguments of those
// entry points are then placeholders: only PEL and BK (code layout, buffers) come from them. Without MVG_G1_SPEC the
// macros are the generic parameters themselves.
#ifdef MVG_G1_SPEC
#ifdef MVG_SLANG_CUDA
static int g1_rt = 0; // G1Args fopt of the launch: bit 4 16-bit, 5 chroma, 6 4:4:4, 7 SATD
#define V_W16 ((g1_rt & 16) != 0)
#define V_CH ((g1_rt & 32) != 0)
#define V_C4 ((g1_rt & 64) != 0)
#define V_DCT ((g1_rt >> 7) & 1)
#else
[vk::constant_id(2)] const bool SC_W16 = false; // 9..16-bit super
[vk::constant_id(3)] const bool SC_CH = false;  // with chroma
[vk::constant_id(4)] const bool SC_C4 = false;  // chroma 4:4:4
[vk::constant_id(5)] const int SC_DCT = 0;      // 1: SATD / SAD-SATD mix
#define V_W16 SC_W16
#define V_CH SC_CH
#define V_C4 SC_C4
#define V_DCT SC_DCT
#endif
#else
#define V_W16 W16
#define V_CH CH
#define V_C4 C4
#define V_DCT DCT
#endif

static const int GR = 32;  // global vector histogram: |vx|, |vy| <= GR
static const int GW = 2 * GR + 1;
static const int UP = 16;    // union vectors measured per tile
static const int HS = 512;   // hash slots per tile (64 blocks x 8 candidates fit)

// development: phase timers of the tile kernels (the host prints them with environment MVG_GNS_PH=1). Cycles of the
// group's first thread between the phase marks, summed over the groups: CUDA into a device variable, other targets into
// the payload buffer at G1Args.o_ph (32 words, cleared per search; the host enables the shader clock feature)
static const bool G1_PH = false;
uint64_t g1_clock()
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "clock64()";
    case spirv:
        return clockARB();
    default:
        return 0;
    }
}
void g1_ph_add(int i, uint64_t dt, RWStructuredBuffer<int> pay, int o)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "mvc_g1_ph_add($0, $1)";
    default:
        if (o >= 0)
            InterlockedAdd(pay[o + i], int(uint(dt)));
        return;
    }
}
void g1_ph(int i, int tid, inout uint64_t t, RWStructuredBuffer<int> pay, int o)
{
    if (G1_PH && tid == 0)
    {
        const uint64_t n = g1_clock();
        g1_ph_add(i, n - t, pay, o);
        t = n;
    }
}

// the plain values of a level dispatch, field by field as the host struct G1Args (mvcuda_gnsearch1_slang.cu)
struct G1Args
{
    int w, h, pitch, eh;               // level picture (samples), plane row stride (ew), plane rows (with the padding)
    int org, ns;                       // sample index of the picture's top left in the plane, samples in the plane
    int hpad, vpad;                    // padding of the plane (samples)
    int nbx, nby;                     // blocks of the level
    int area_w, area_h, hpad_s, vpad_s; // search limits (MAnalyse)
    int lambda;                        // lambda of the level (MAnalyse: lambda / pel^2, plevel scaling), 8-bit units
    int lsad;                          // lsad scaled by the block area and the sample depth (MAnalyse)
    int pnew, pzero, pglobal;          // penalties (/256) of a new vector, the zero vector, the global vector
    int gon;                           // 1: the global vector rule is on (MAnalyse global=true)
    int mdsh;                          // lambda term shift: 8 (8-bit samples) or 16 - bits
    int o_pay;                         // payload word offset of the level's size word
    int o_cpay, cnbx, cnby;            // the level above: payload offset, blocks (o_cpay < 0: coarsest level)
    int o_bins, o_gk;                  // this level's histogram and global key (payload buffer words; o_bins < 0: none)
    int o_cgk;                         // the level above's global key (< 0: no global vector candidate)
    int words;                         // > 0 (level 0 only): payload words, written into the header
    int st, rad;                       // search of the level around its best candidate: 3 exhaustive +-rad, 4 hexagon
    int bsad;                          // bad-block rescue (level 0): badSAD scaled to the block area and sample depth
    int brange;                        // badrange: > 0 UMH search, < 0 expanding exhaustive search, 0 off
    int meander;                       // 1: the rescue's soft limit counts the blocks in meander order
    int o_list;                        // payload buffer word of the rescue list (count, then block indices)
    int pel;                           // 1, or 2 / 4 (level 0 of a pel 2 / 4 super): vectors and limits in half / quarter samples
    int o_ph;                          // development (G1_PH): payload word of the phase sums (< 0: none)
    // chroma (the _c kernels): the level's chroma planes (both the same geometry), read from the super frame's buffer
    int cpitch, cns, corg;             // row stride, samples, sample index of the picture's top left in a plane
    int cxs, cys;                      // log2 of the subsampling (4:2:0: 1, 1; 4:2:2: 1, 0)
    int csh;                           // the chroma SAD's shift (> 0 right, < 0 left; MAnalyse's effective chroma scale)
    int cu0, cu1, cu2, cu3;            // sample offsets of the U plane's sub-sample planes in the buffer (pel 1: cu0)
    int cv0, cv1, cv2, cv3;            // the same for V
    // block geometry: block size (16, or 32 in the B32 kernels), overlap, step (size - overlap)
    int bsz, ov, stp;
    // pel 4 (level 0): sample offsets in the super frame buffer of the luma sub-sample plane 0 and the distance of the
    // planes, the distance of the chroma planes' sub-sample planes (from cu0 / cv0)
    int lo0, lstr, cstr;
    // vertical block geometry (rectangular blocks; bsz / ov / stp above are the horizontal ones): height, overlap, step
    int bszV, ovV, stpV;
    // field-based clips (level 0 of a pel 2 / 4 search between fields of different parity): the vertical shift of the
    // zero vector and the global vector, in vector units (the second search of a pair kernel: negated); else 0
    int fsh;
    // temporal candidate: payload buffer word of this level's size word in the previous frame's payload (its vector of
    // the block is one more candidate, with the spatial predictors' cost rule); < 0: none
    int o_tp;
    // refinement passes of a finer level (k_g1_fnbr): payload buffer word of the previous pass's size word (the same
    // block grid as this level); options: bit 1 trymany (see many_on)
    int o_ppay, fopt;
    // luma cost mode of the DCT 1 kernels (dct 5: SATD; 6 .. 10: SAD and SATD mixed, see mix_fin); the mean luma change
    // of the coarsest level (dct 6 / 9): payload buffer word of its three partial sums (< 0: none, weight 0), the
    // coarsest level's block count; dw: the level's SATD weight (0 .. 16, set in the kernel from the sums)
    int dmode, o_dl, dln, dw;
};

// the reference plane's four sub-sample planes (pel 2: full, horizontal half, vertical half, both; pel 1: the plane four
// times), each as 16-byte and as 4-byte words
#define REF_PARAMS StructuredBuffer<uint4> r4, StructuredBuffer<uint> r1, StructuredBuffer<uint4> r4h, \
    StructuredBuffer<uint> r1h, StructuredBuffer<uint4> r4v, StructuredBuffer<uint> r1v, StructuredBuffer<uint4> r4d, \
    StructuredBuffer<uint> r1d
#define REF_ARGS r4, r1, r4h, r1h, r4v, r1v, r4d, r1d
#define REF_ONE r4, r1, r4, r1, r4, r1, r4, r1

// the plain values of the clearing dispatch (host struct G1ClrArgs)
struct G1ClrArgs
{
    int o_zero, nzero;        // payload buffer words cleared (histograms, global keys)
};

// vector code: 31 bits, never negative (-1: none); vx in bits 0..15 (-32768 .. 32767), vy in bits 16..30
// (-16384 .. 16383). The code order is vy, then vx (the tie order of equal costs). The filter refuses frames whose
// search limits leave this range.
static const int VC_BITS = 31;
int vcode(int vx, int vy) { return ((vy + 16384) << 16) | (vx + 32768); }
int cvx(int c) { return (c & 0xFFFF) - 32768; }
int cvy(int c) { return (c >> 16) - 16384; }

// search limits of a block at (x0, y0): l0 <= vx < l1, l2 <= vy < l3
struct Lim
{
    int l0, l1, l2, l3;
    bool ok(int x, int y) { return x >= l0 && x < l1 && y >= l2 && y < l3; }
};

Lim lim_of(G1Args a, int x0, int y0)
{
    Lim k;
    // in vector units (pel 2: half samples, MAnalyse's limits times pel)
    k.l0 = -(x0 + a.hpad_s) * a.pel;
    k.l1 = (a.area_w - x0 - a.bsz + a.hpad_s) * a.pel;
    k.l2 = -(y0 + a.vpad_s) * a.pel;
    k.l3 = (a.area_h - y0 - a.bszV + a.vpad_s) * a.pel;
    return k;
}

// The cost rules of one block, as MAnalyse (PlaneOfBlocks::PseudoEPZSearch, CheckMV0, CheckMV, FetchPredictors):
//   predictor p (the block's vector interpolated from the level above, InterpolatePrediction, clamped): SAD
//   zero vector: SAD + pzero * SAD / 256
//   global vector g (clamped): SAD + pglobal * SAD / 256
//   spatial predictors (CheckMV0) and the zero vector (MAnalyse's fifth predictor without a temporal one):
//     SAD + nlam * |v - p|^2 >> mdsh
//   any other vector, a new vector (CheckMV, the refine steps): SAD + nlam * |v - p|^2 >> mdsh + pnew * SAD / 256
//   nlam = lambda * (lsad / (lsad + (sad_p >> 1)))^2 in IEEE double, truncated (sad_p: the SAD interpolated with p);
//     0 on the first block row of a level (MAnalyse: the first row of a slice, one slice per frame)
// MAnalyse keeps the first of the lowest costs it meets on its search path, where a vector can be met in several roles;
// here a vector's cost is the lowest of all rules that apply to it, so the minimum does not depend on the order.
// How this search maps onto them:
//   - spatial predictors: MAnalyse takes the left / top / top-right blocks of the same level (searched before the
//     block); here the 2 x the parent block's vector and 2 x the vectors of its 4 neighbours (the level above), so every
//     block of a level runs in parallel
//   - the vectors of the tile candidate union that are none of the block's own predictors, and the +-1 box around the
//     best one, are new vectors (MAnalyse's refine search pays pnew for every vector it meets)
//   - coarsest level: no block of it is searched before another, so every block uses the predictor MAnalyse gives a
//     block without searched neighbours (the zero vector, SAD 0) and the global vector of the coarsest level (zero);
//     the dense box positions are new vectors
//   - global vector of a finer level: the most frequent vector of the level above, doubled (MAnalyse estimates it from the
//     level above's vectors), zero when the level above has no vector within +-GR
// The cost is evaluated in 64 bits and kept within [0, 2^33 - 1] (MAnalyse's 32-bit cost would overflow there; a block's
// own predictor costs its SAD alone, below 2^28, so the bound never decides a block's vector).
struct BCtx
{
    int px, py;    // predictor (clamped)
    int nlam;      // faded lambda of the block
    int gx, gy;    // global vector (clamped; used when a.gon != 0)
    int n;         // spatial predictors
    int c[5];      // their vector codes (clamped)

    bool has(int vx, int vy)
    {
        const int k = vcode(vx, vy);
        bool r = false;
        [ForceUnroll] for (int i = 0; i < 5; i++) // unrolled: constant indices keep c in registers
            r = r || (i < n && c[i] == k);
        return r;
    }
};

int64_t min64(int64_t p, int64_t q) { return p < q ? p : q; }

uint64_t cost_key(G1Args a, BCtx b, uint sad, int vx, int vy)
{
    const int64_t s = int64_t(sad);
    const int64_t dx = vx - b.px, dy = vy - b.py;
    const int64_t md = (int64_t(b.nlam) * (dx * dx + dy * dy)) >> a.mdsh;
    int64_t cost = s + md + ((int64_t(a.pnew) * s) >> 8);
    const bool zero = vx == 0 && vy == a.fsh; // the zero vector (field-based: shifted)
    if (zero || b.has(vx, vy))
        cost = min64(cost, s + md);
    if (vx == b.px && vy == b.py)
        cost = min64(cost, s);
    if (zero)
        cost = min64(cost, s + ((int64_t(a.pzero) * s) >> 8));
    if (a.gon != 0 && vx == b.gx && vy == b.gy)
        cost = min64(cost, s + ((int64_t(a.pglobal) * s) >> 8));
    const int64_t CMAX = (int64_t(1) << (64 - VC_BITS)) - 1;
    cost = cost < 0 ? int64_t(0) : (cost > CMAX ? CMAX : cost);
    return (uint64_t(cost) << VC_BITS) | uint64_t(vcode(vx, vy));
}

// the cost rules of a block of the coarsest level (by: its block row)
BCtx top_ctx(G1Args a, int by)
{
    BCtx b;
    b.px = 0;
    b.py = 0;
    b.nlam = calc_nlambda_int(a.lambda, a.lsad, 0, by == 0 ? 1 : 0);
    b.gx = 0;
    b.gy = 0;
    b.n = 0;
    [ForceUnroll] for (int i = 0; i < 5; i++)
        b.c[i] = -1;
    return b;
}

int key_code(uint64_t k) { return int(uint(k & 0x7FFFFFFFull)); }

// packed global key of a histogram bin with cnt votes: higher is better (count, then shorter, then smaller vy, vx)
int gkey(int cnt, int vx, int vy)
{
    const int m = abs(vx) + abs(vy);
    const int idx = 2 * (vy + GR) + (vx > 0 ? 1 : 0);
    return (min(cnt, 65535) << 15) | ((64 - m) << 8) | (255 - idx);
}

// the global vector of the level above, doubled (0, 0 without one), times pel (MAnalyse's global predictor in the level's
// vector units)
void global_of(G1Args a, RWStructuredBuffer<int> pay, out int gx, out int gy)
{
    gx = 0;
    gy = a.fsh; // field-based: shifted vertically as the zero vector
    if (a.o_cgk < 0)
        return;
    const int g = pay[a.o_cgk];
    if (g == 0)
        return;
    const int idx = 255 - (g & 255), m = 64 - ((g >> 8) & 127);
    const int vy = (idx >> 1) - GR, ax = m - abs(vy);
    gx = 2 * a.pel * ((idx & 1) != 0 ? ax : -ax);
    gy = 2 * a.pel * vy + a.fsh;
}

// one vote of n blocks for vector code c in this level's histogram
void hist_add(G1Args a, RWStructuredBuffer<int> pay, int c, int n)
{
    const int vx = cvx(c), vy = cvy(c);
    if (abs(vx) > GR || abs(vy) > GR)
        return;
    int old;
    InterlockedAdd(pay[a.o_bins + (vy + GR) * GW + vx + GR], n, old);
    InterlockedMax(pay[a.o_gk], gkey(old + n, vx, vy));
}

// the predictor of block (bx, by) interpolated from the vectors and SADs of the level above as MAnalyse's
// InterpolatePrediction (blocks 16, overlap 8, pel 1: weights 2 / 0 for odd, 1 / 1 for even block indices, including
// its handling of the picture edges), not yet clamped; pel 2: in half samples (the shift is 2 instead of 3)
struct IpBlk
{
    int b1, b2, b3, b4;     // blocks of the level above
    int a11, a21, a12, a22; // their weights
}

IpBlk interp_blocks(G1Args a, int bx, int by)
{
    const int i = min(bx, 2 * a.cnbx - 1), j = min(by, 2 * a.cnby - 1);
    const int offx = (i & 1) != 0 ? 1 : -1, offy = (j & 1) != 0 ? 1 : -1;
    const int c = (j >> 1) * a.cnbx + (i >> 1);
    const bool ei = i == 0 || i >= 2 * a.cnbx - 1, ej = j == 0 || j >= 2 * a.cnby - 1;
    int b1 = c, b2 = c, b3 = c, b4 = c;
    if (ei)
    {
        if (!ej)
        {
            b3 = c + offy * a.cnbx;
            b4 = b3;
        }
    }
    else if (ej)
    {
        b3 = c + offx;
        b4 = b3;
    }
    else
    {
        b2 = c + offx;
        b3 = c + offy * a.cnbx;
        b4 = b3 + offx;
    }
    // MAnalyse's weights of a small overlap (overlap <= size / 2); 16 / 8: 32 or 16 of 32, then / 64
    const int odd = 3 * a.bsz - 2 * a.ov, even = 3 * a.bsz - 4 * a.ov, q = 4 * a.stp;
    const int oddv = 3 * a.bszV - 2 * a.ovV, evenv = 3 * a.bszV - 4 * a.ovV, qv = 4 * a.stpV;
    const int ax1 = offx > 0 ? odd : even, ax2 = q - ax1, ay1 = offy > 0 ? oddv : evenv, ay2 = qv - ay1;
    IpBlk r;
    r.b1 = b1;
    r.b2 = b2;
    r.b3 = b3;
    r.b4 = b4;
    r.a11 = ax1 * ay1;
    r.a21 = ax2 * ay1;
    r.a12 = ax1 * ay2;
    r.a22 = ax2 * ay2;
    return r;
}

// the predictor from the four blocks' vectors and SADs (interp_pred)
void interp_of(G1Args a, IpBlk w, int x1, int y1, uint s1, int x2, int y2, uint s2, int x3, int y3, uint s3, int x4, int y4,
    uint s4, out int px, out int py, out int ps)
{
    const int nov = a.stp * a.stpV; // MAnalyse's normov
    const int x = (w.a11 * x1 + w.a21 * x2 + w.a12 * x3 + w.a22 * x4) / nov;
    const int y = (w.a11 * y1 + w.a21 * y2 + w.a12 * y3 + w.a22 * y4) / nov;
    const int64_t s = (int64_t(w.a11) * int64_t(s1) + int64_t(w.a21) * int64_t(s2) + int64_t(w.a12) * int64_t(s3)
        + int64_t(w.a22) * int64_t(s4)) / nov;
    const int nf = a.pel == 2 ? 2 : (a.pel == 4 ? 1 : 3); // 3 - log2(pel)
    px = x >> nf;
    py = y >> nf;
    // no overlap: MAnalyse's 9 / 3 / 3 / 1 weights (the same as above) with a rounding term
    ps = int((s + (a.ov == 0 && a.ovV == 0 ? 8 : 0)) >> 4);
}

void interp_pred(G1Args a, RWStructuredBuffer<int> pay, int bx, int by, out int px, out int py, out int ps)
{
    const IpBlk w = interp_blocks(a, bx, by);
    const int b1 = w.b1, b2 = w.b2, b3 = w.b3, b4 = w.b4;
    const int o = a.o_cpay + 1;
    interp_of(a, w, pay[o + 3 * b1], pay[o + 3 * b1 + 1], uint(pay[o + 3 * b1 + 2]), pay[o + 3 * b2], pay[o + 3 * b2 + 1],
        uint(pay[o + 3 * b2 + 2]), pay[o + 3 * b3], pay[o + 3 * b3 + 1], uint(pay[o + 3 * b3 + 2]), pay[o + 3 * b4],
        pay[o + 3 * b4 + 1], uint(pay[o + 3 * b4 + 2]), px, py, ps);
}

// the candidates of block (bx, by) (at most 8, clamped to the limits, without duplicates: the predictor, 2 x the
// parent block's vector and its 4 neighbours, zero, the global vector) and the block's cost rules
int make_cands(G1Args a, RWStructuredBuffer<int> pay, Lim L, int gx, int gy, int bx, int by, inout int ox[8],
    inout int oy[8], out BCtx bc)
{
    const int cbx = min(bx >> 1, a.cnbx - 1), cby = min(by >> 1, a.cnby - 1);
    int vx[8], vy[8];
    int ip, jp, ps;
    interp_pred(a, pay, bx, by, ip, jp, ps);
    int nv = 0;
    vx[nv] = ip; vy[nv] = jp; nv++;
    const int o = a.o_cpay + 1 + 3 * (cby * a.cnbx + cbx);
    const int sc = 2 * a.pel; // the level above's vectors in this level's units
    vx[nv] = sc * pay[o]; vy[nv] = sc * pay[o + 1]; nv++;
    if (cbx > 0) { vx[nv] = sc * pay[o - 3]; vy[nv] = sc * pay[o - 2]; nv++; }
    if (cbx + 1 < a.cnbx) { vx[nv] = sc * pay[o + 3]; vy[nv] = sc * pay[o + 4]; nv++; }
    if (cby > 0) { const int q = o - 3 * a.cnbx; vx[nv] = sc * pay[q]; vy[nv] = sc * pay[q + 1]; nv++; }
    if (cby + 1 < a.cnby) { const int q = o + 3 * a.cnbx; vx[nv] = sc * pay[q]; vy[nv] = sc * pay[q + 1]; nv++; }
    const int nsp = nv - 1; // the spatial predictors: vx[1 .. nsp]
    vx[nv] = 0; vy[nv] = a.fsh; nv++;
    if (a.o_cgk >= 0) { vx[nv] = gx; vy[nv] = gy; nv++; }
    bc.px = clampi(ip, L.l0, L.l1 - 1);
    bc.py = clampi(jp, L.l2, L.l3 - 1);
    bc.nlam = calc_nlambda_int(a.lambda, a.lsad, ps, by == 0 ? 1 : 0);
    bc.gx = clampi(gx, L.l0, L.l1 - 1);
    bc.gy = clampi(gy, L.l2, L.l3 - 1);
    bc.n = nsp;
    [ForceUnroll] for (int i = 0; i < 5; i++)
        bc.c[i] = i < nsp ? vcode(clampi(vx[i + 1], L.l0, L.l1 - 1), clampi(vy[i + 1], L.l2, L.l3 - 1)) : -1;
    int n = 0;
    for (int i = 0; i < nv; i++)
    {
        const int x = clampi(vx[i], L.l0, L.l1 - 1), y = clampi(vy[i], L.l2, L.l3 - 1);
        bool dup = false;
        for (int j = 0; j < n; j++)
            dup = dup || (ox[j] == x && oy[j] == y);
        if (!dup)
        {
            ox[n] = x;
            oy[n] = y;
            n++;
        }
    }
    return n;
}

// the arguments of the search of group z: the second search of a pair kernel (z 1, source and reference swapped) has
// the opposite field shift
G1Args fsh_z(G1Args a, uint3 gid)
{
    G1Args r = a;
    if (gid.z != 0)
        r.fsh = -a.fsh;
    return r;
}

// temporal=true: the previous frame's vector of block b of this level (clamped) as one more candidate, with the cost
// rules of the block where it counts as a spatial predictor (SAD + the lambda term); false (the same in the whole
// dispatch): no temporal candidate
bool tp_cand(G1Args a, RWStructuredBuffer<int> pay, int b, Lim L, BCtx bc, out int tx, out int ty, out BCtx bt)
{
    bt = bc;
    tx = 0;
    ty = 0;
    if (a.o_tp < 0)
        return false;
    const int o = a.o_tp + 1 + 3 * b;
    tx = clampi(pay[o], L.l0, L.l1 - 1);
    ty = clampi(pay[o + 1], L.l2, L.l3 - 1);
    bt.n = 1;
    bt.c[0] = vcode(tx, ty);
    return true;
}

// acc + the SAD of two 16-bit lanes
uint sada(uint acc, uint s, uint r)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "mvc_sad_u16x2($0, $1, $2)";
    default:
        const int x = int(s & 0xffffu) - int(r & 0xffffu), y = int(s >> 16) - int(r >> 16);
        return acc + uint(abs(x) + abs(y));
    }
}

// acc + the SAD of four bytes
uint sadb(uint acc, uint s, uint r)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "mvc_sad_u8x4($0, $1, $2)";
    default:
        uint t = acc;
        [ForceUnroll] for (int k = 0; k < 32; k += 8)
            t += uint(abs(int((s >> uint(k)) & 255u) - int((r >> uint(k)) & 255u)));
        return t;
    }
}

// true where 8-bit samples are compared as bytes (a 4-byte SAD instruction: CUDA); elsewhere the tile kernels widen them to
// 16-bit lanes
bool bytes_sad()
{
    __target_switch
    {
    case cuda:
        return true;
    default:
        return false;
    }
}

// 8 bytes of an 8-bit plane (b1: 4-byte words, ns samples) from sample index i0 (any alignment), clamped as load8
uint2 load8b(StructuredBuffer<uint> b1, int i0, int ns)
{
    const int i = clampi(i0, 0, ns - 1);
    const int w0 = i >> 2, wl = (ns - 1) >> 2;
    const uint sh = uint(i & 3) * 8u;
    const uint x0 = b1[w0], x1 = b1[min(w0 + 1, wl)], x2 = b1[min(w0 + 2, wl)];
    return uint2(funnel_r(x0, x1, sh), funnel_r(x1, x2, sh));
}

uint sad4(uint4 s, uint4 r) { return sada(sada(sada(sada(0u, s.x, r.x), s.y, r.y), s.z, r.z), s.w, r.w); }

// ---- SATD (dct 5): the sum of the absolute coefficients of the 4x4 Hadamard transforms of the difference, halved ----
// The coefficients pair up in the last butterfly as |a + b| + |a - b| = 2 max(|a|, |b|), so the sum of every 4x4
// transform is even: halving the block's total gives the same value as halving each 4x4 or 8x4 part. The kernels with
// DCT 1 sum the unhalved lane parts over the wave and halve the block's sum (luma_fin).

// 4-point Hadamard transform in place (the coefficient order does not matter: only their absolute sum is used)
void had4(inout int x0, inout int x1, inout int x2, inout int x3)
{
    const int t0 = x0 + x1, t1 = x0 - x1, t2 = x2 + x3, t3 = x2 - x3;
    x0 = t0 + t2;
    x1 = t1 + t3;
    x2 = t0 - t2;
    x3 = t1 - t3;
}

// the 8 differences s - r of 8 samples held as two 16-bit samples per word, horizontally transformed per 4 samples
void hdiff8(uint4 s, uint4 r, out int d[8])
{
    d[0] = int(s.x & 0xFFFFu) - int(r.x & 0xFFFFu);
    d[1] = int(s.x >> 16) - int(r.x >> 16);
    d[2] = int(s.y & 0xFFFFu) - int(r.y & 0xFFFFu);
    d[3] = int(s.y >> 16) - int(r.y >> 16);
    d[4] = int(s.z & 0xFFFFu) - int(r.z & 0xFFFFu);
    d[5] = int(s.z >> 16) - int(r.z >> 16);
    d[6] = int(s.w & 0xFFFFu) - int(r.w & 0xFFFFu);
    d[7] = int(s.w >> 16) - int(r.w >> 16);
    had4(d[0], d[1], d[2], d[3]);
    had4(d[4], d[5], d[6], d[7]);
}

// a lane's part of the doubled SATD: the lane holds 8 samples of one block row; the 4 rows of a transform are held by
// the lanes L, L + D, L + 2 D, L + 3 D (L a multiple of 4 D: lane = D * row + the lane's column part). Wave operations:
// every lane of the wave calls it (lanes outside the block too: their results are masked by the caller; row groups of
// 4 lie wholly inside or outside a block whose height is a multiple of 4).
uint satd_lane<let D : int>(uint4 s, uint4 r)
{
    int d[8];
    hdiff8(s, r, d);
    const int lane = wave_lane();
    uint acc = 0;
    [ForceUnroll] for (int k = 0; k < 8; k++)
    {
        int v = d[k];
        int p = wave_xor(v, D);
        v = (lane & D) == 0 ? v + p : p - v;
        p = wave_xor(v, 2 * D);
        v = (lane & (2 * D)) == 0 ? v + p : p - v;
        acc += uint(abs(v));
    }
    return acc;
}

// the doubled SATD of 4 rows of 8 samples (one thread; s0 .. s3 source rows, r0 .. r3 reference rows)
uint satd_rows4(uint4 s0, uint4 s1, uint4 s2, uint4 s3, uint4 r0, uint4 r1, uint4 r2, uint4 r3)
{
    int a[8], b[8], c[8], e[8];
    hdiff8(s0, r0, a);
    hdiff8(s1, r1, b);
    hdiff8(s2, r2, c);
    hdiff8(s3, r3, e);
    uint acc = 0;
    [ForceUnroll] for (int k = 0; k < 8; k++)
    {
        int x0 = a[k], x1 = b[k], x2 = c[k], x3 = e[k];
        had4(x0, x1, x2, x3);
        acc += uint(abs(x0) + abs(x1) + abs(x2) + abs(x3));
    }
    return acc;
}

// a lane's luma part of a position (DCT 0: SAD; 1: the doubled SATD, lanes in rows at distance D, see satd_lane)
uint luma_lane<let DCT : int, let D : int>(uint4 s, uint4 r)
{
    if (V_DCT == 0)
        return sad4(s, r);
    return satd_lane<D>(s, r);
}

// the luma cost of a position from the sum of its lane parts
uint luma_fin<let DCT : int>(uint v)
{
    if (V_DCT == 0)
        return v;
    return v >> 1;
}

// ---- dct 6 .. 10: SAD and SATD mixed per position (runtime mode a.dmode of the DCT 1 kernels) ----
// A position's parts: x the doubled SATD, y the SAD, z the source block's luma sum, w the reference block's luma sum
// (lane parts first, block totals after the sums). The cost from the totals is integer: SAD, SATD and the sums are
// exact, the mix truncates as the formulas in mix_fin.

// whether the DCT 1 kernels mix SAD and SATD (dct 6 .. 10; dct 5: SATD only, the other paths)
bool mix_on(G1Args a) { return a.dmode > 5; }

// the luma sum of a lane's 8 samples (two 16-bit samples per word)
uint lsum8(uint4 v)
{
    const uint4 t = (v & 0xFFFFu) + (v >> 16);
    return t.x + t.y + t.z + t.w;
}

// a lane's mix parts of a position (the doubled SATD with rows at lane distance D, see satd_lane; wave operations)
uint4 mix_lane<let D : int>(uint4 s, uint4 r) { return uint4(satd_lane<D>(s, r), sad4(s, r), lsum8(s), lsum8(r)); }

// the parts masked (m: all ones or 0)
uint4 mix_mask(uint4 v, uint m) { return uint4(v.x & m, v.y & m, v.z & m, v.w & m); }

// the block totals of the lane parts (wave sums; dct 6 / 9 need no luma sums, and no SATD while the weight is 0)
uint4 mix_sum(G1Args a, uint4 v)
{
    const bool gw = a.dmode == 6 || a.dmode == 9;
    uint4 t = uint4(0, 0, 0, 0);
    t.y = uint(wave_sum(int(v.y)));
    if (!gw || a.dw > 1 || (a.dmode == 6 && a.dw > 0))
        t.x = uint(wave_sum(int(v.x)));
    if (!gw)
    {
        t.z = uint(wave_sum(int(v.z)));
        t.w = uint(wave_sum(int(v.w)));
    }
    return t;
}

// the parts summed over lane groups of 2^K lanes (xor shuffles; every lane of a group gets its group's totals)
uint4 mix_xsum<let K : int>(uint4 v)
{
    [ForceUnroll] for (int d = 1; d < (1 << K); d <<= 1)
        v += uint4(wave_xor(v.x, d), wave_xor(v.y, d), wave_xor(v.z, d), wave_xor(v.w, d));
    return v;
}

// the luma cost of a position from its totals t:
//  6: SAD and SATD weighted by w = a.dw (0 .. 16, from the coarsest level's mean luma change): (SAD (16 - w) + SATD w) / 16
//  9: as 6 with half the weight (w / 2, from w 2 on)
//  7 / 8 / 10: SAD, or where the luma sums differ by more than (source + reference) / 32 (10: / 16) a mix:
//  7: SAD / 2 + SATD / 2; 8: SAD / 4 + SATD / 2 + SATD / 4; 10: SAD / 2 + SATD / 4 + SAD / 4
uint mix_fin(G1Args a, uint4 t)
{
    const uint satd = t.x >> 1, sad = t.y;
    const int m = a.dmode;
    if (m == 6 || m == 9)
    {
        const int w = m == 6 ? a.dw : (a.dw > 1 ? a.dw / 2 : 0);
        if (w <= 0)
            return sad;
        // (sad (16 - w) + satd w) / 16 without a 32-bit overflow (all terms non-negative)
        const uint wa = uint(16 - w), wb = uint(w);
        return (sad >> 4) * wa + (satd >> 4) * wb + (((sad & 15u) * wa + (satd & 15u) * wb) >> 4);
    }
    const int sl = int(t.z), rl = int(t.w);
    if (abs(sl - rl) <= ((sl + rl) >> (m == 10 ? 4 : 5)))
        return sad;
    if (m == 7)
        return sad / 2 + satd / 2;
    if (m == 8)
        return sad / 4 + satd / 2 + satd / 4;
    return sad / 2 + satd / 4 + sad / 4;
}

// the luma cost of a position of a lane layout with rows at lane distance D over the whole wave (m: the lane's mask)
uint luma_wave<let DCT : int, let D : int>(G1Args a, uint4 s, uint4 r, uint m)
{
    if (V_DCT != 0 && mix_on(a))
        return mix_fin(a, mix_sum(a, mix_mask(mix_lane<D>(s, r), m)));
    return luma_fin<DCT>(uint(wave_sum(int(luma_lane<DCT, D>(s, r) & m))));
}

// the SATD weight of a finer level (dct 6 / 9): min(16, (|mean luma change| >> (bits - 8)) / block area), the mean
// over the coarsest level's blocks of (reference luma sum at vector 0 - source luma sum), truncated towards 0. The
// coarsest level's kernel k_g1_lchg adds each block's difference d into three words: d >> 20, (d >> 10) & 1023,
// d & 1023 (exact int32 sums for up to 2^21 blocks); the division runs in 10-bit steps (no 64-bit arithmetic).
int luma_weight(G1Args a, RWStructuredBuffer<int> pay)
{
    int h = pay[a.o_dl], m = pay[a.o_dl + 1], l = pay[a.o_dl + 2];
    m += l >> 10;
    l &= 1023;
    h += m >> 10;
    m &= 1023;
    int r = (m << 10) | l; // total = h 2^20 + r, 0 <= r < 2^20
    if (h < 0)
    {
        // |total| = h' 2^20 + r'
        if (r != 0)
        {
            h = -h - 1;
            r = (1 << 20) - r;
        }
        else
            h = -h;
    }
    const int n = a.dln;
    const int qh = h / n;
    int rem = h - qh * n;
    int x = (rem << 10) | (r >> 10);
    const int qm = x / n;
    rem = x - qm * n;
    x = (rem << 10) | (r & 1023);
    const int ql = x / n;
    const int mean = (qh << 20) + (qm << 10) + ql; // trunc(|total| / n)
    // bits - 8 = 8 - mdsh (mdsh: 8 for 8-bit samples, else 16 - bits)
    return min(16, (mean >> (8 - a.mdsh)) / (a.bsz * a.bszV));
}

// the arguments with the level's SATD weight (DCT 1 kernels with a.o_dl >= 0; else unchanged)
G1Args dw_of<let DCT : int>(G1Args a, RWStructuredBuffer<int> pay)
{
    G1Args b = a;
    if (V_DCT != 0 && a.o_dl >= 0)
        b.dw = luma_weight(a, pay);
    return b;
}

// one sample of a plane held as 4-byte words (8-bit: 4 samples per word, 16-bit: 2; the first in the low bits)
uint sample1<let W16 : bool>(StructuredBuffer<uint> b1, int i)
{
    if (V_W16)
        return (b1[i >> 1] >> (uint(i & 1) * 16u)) & 0xFFFFu;
    return (b1[i >> 2] >> (uint(i & 3) * 8u)) & 0xFFu;
}

// dct 6 / 9, coarsest level: each block's (reference luma sum at vector 0 - source luma sum) into the three words at
// a.o_dl (see luma_weight); one wave per block
void lchg_body<let W16 : bool>(uint3 gid, uint3 gtid, G1Args a, StructuredBuffer<uint> s1, StructuredBuffer<uint> r1,
    RWStructuredBuffer<int> pay)
{
    const int tid = int(gtid.x), lane = tid & 31;
    const int b = int(gid.x) * 8 + (tid >> 5);
    if (b >= a.nbx * a.nby) // the same in every lane of a wave
        return;
    const int bx = b % a.nbx, by = b / a.nbx;
    const int p0 = a.org + by * a.stpV * a.pitch + bx * a.stp;
    int d = 0;
    for (int i = lane; i < a.bsz * a.bszV; i += 32)
    {
        const int y = i / a.bsz, x = i - y * a.bsz;
        const int p = p0 + y * a.pitch + x;
        d += int(sample1<W16>(r1, p)) - int(sample1<W16>(s1, p));
    }
    d = wave_sum(d);
    if (lane == 0)
    {
        InterlockedAdd(pay[a.o_dl], d >> 20);
        InterlockedAdd(pay[a.o_dl + 1], (d >> 10) & 1023);
        InterlockedAdd(pay[a.o_dl + 2], d & 1023);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_lchg(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint> r1, uniform RWStructuredBuffer<int> pay)
{
    lchg_body<false>(gid, gtid, a, s1, r1, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_lchg_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint> r1, uniform RWStructuredBuffer<int> pay)
{
    lchg_body<true>(gid, gtid, a, s1, r1, pay);
}

// two bytes (bits 0..15 of v) as two 16-bit lanes
uint wid(uint v) { return (v & 0xFFu) | ((v & 0xFF00u) << 8); }

// 8 samples of a plane of ns samples from sample index i (any alignment) as 4 words of two 16-bit lanes. 16-bit planes
// (b4): two aligned 16-byte loads; 8-bit planes (b1): three aligned words. i is clamped to the plane and the loads to its
// last word, so a read never leaves the plane's buffer; samples past the plane's end are garbage (never used).
uint4 load8<let W16 : bool>(StructuredBuffer<uint4> b4, StructuredBuffer<uint> b1, int i0, int ns)
{
    const int i = clampi(i0, 0, ns - 1);
    if (!V_W16)
    {
        const int w0 = i >> 2, wl = (ns - 1) >> 2;
        const uint sh = uint(i & 3) * 8u;
        const uint x0 = b1[w0], x1 = b1[min(w0 + 1, wl)], x2 = b1[min(w0 + 2, wl)];
        const uint lo = funnel_r(x0, x1, sh), hi = funnel_r(x1, x2, sh);
        return uint4(wid(lo), wid(lo >> 16), wid(hi), wid(hi >> 16));
    }
    const int wi = i >> 1, wa = wi & ~3, dw = wi - wa;
    const uint sh = uint(i & 1) * 16u;
    const uint4 A = b4[wa >> 2], B = b4[min((wa >> 2) + 1, (ns - 1) >> 3)];
    const uint w[8] = { A.x, A.y, A.z, A.w, B.x, B.y, B.z, B.w };
    uint s[5];
    [ForceUnroll] for (int k = 0; k < 5; k++)
    {
        uint v = w[k];
        [ForceUnroll] for (int d = 1; d < 4; d++)
            if (k + d < 8)
                v = (dw == d) ? w[k + d] : v;
        s[k] = v;
    }
    return uint4(funnel_r(s[0], s[1], sh), funnel_r(s[1], s[2], sh), funnel_r(s[2], s[3], sh), funnel_r(s[3], s[4], sh));
}

uint64_t wave_xor64(uint64_t v, int m)
{
    const uint lo = wave_xor(uint(v & 0xFFFFFFFFull), m), hi = wave_xor(uint(v >> 32), m);
    return (uint64_t(hi) << 32) | uint64_t(lo);
}

// 8 reference samples of a lane at vector (vx, vy) (rb: the lane's sample index at vector 0). PEL 2 (vectors in half
// samples): the sub-sample plane of the vector's fractions, at the vector's whole-sample part; the plane choice is the same
// in every lane of a wave in the callers (one position per wave), so the branch does not diverge. PEL 4 (vectors in
// quarter samples): 16 sub-sample planes (index fx + 4 fy), read from the whole super frame buffer in r1h at the sample
// offset lo0 + index * lstr (the planes lie at equal distances in the buffer).
uint4 load_ref<let W16 : bool, let PEL : int>(REF_PARAMS, G1Args a, int rb, int vx, int vy)
{
    if (PEL == 1)
        return load8<W16>(r4, r1, rb + vy * a.pitch + vx, a.ns);
    if (PEL == 4)
        return cload<W16>(r1h, a.lo0 + ((vx & 3) | ((vy & 3) << 2)) * a.lstr, rb + (vy >> 2) * a.pitch + (vx >> 2), a.ns);
    const int i = rb + (vy >> 1) * a.pitch + (vx >> 1);
    const int sub = (vx & 1) | ((vy & 1) << 1);
    if (sub == 0)
        return load8<W16>(r4, r1, i, a.ns);
    if (sub == 1)
        return load8<W16>(r4h, r1h, i, a.ns);
    if (sub == 2)
        return load8<W16>(r4v, r1v, i, a.ns);
    return load8<W16>(r4d, r1d, i, a.ns);
}

// ---- chroma (the _c kernels: chroma=true, 4:2:0 and 4:2:2) ---------------------------------------------------------
// As MAnalyse's chroma motion: the cost SAD of a vector is the luma SAD plus (U SAD + V SAD) of the chroma block (8x8
// for 4:2:0, 8x16 for 4:2:2) at the chroma vector, shifted by csh. The chroma vector is the luma vector divided by the
// subsampling, rounded half away from zero; at pel 2 its fraction picks the chroma sub-sample plane. The chroma planes
// are read from the whole super frame buffer (cs: source, cr: reference) at the plane offsets of G1Args (cu*, cv*).
// The luma kernels are the same functions with CH false (no chroma code).

// 8 samples of a chroma plane (sample offset base in b1, ns samples) from plane index i0 as 4 words of two 16-bit lanes;
// clamped to the plane as load8
uint4 cload<let W16 : bool>(StructuredBuffer<uint> b1, int base, int i0, int ns)
{
    const int i = clampi(i0, 0, ns - 1);
    if (!V_W16)
    {
        const int wb = base >> 2, w0 = i >> 2, wl = (ns - 1) >> 2;
        const uint sh = uint(i & 3) * 8u;
        const uint x0 = b1[wb + w0], x1 = b1[wb + min(w0 + 1, wl)], x2 = b1[wb + min(w0 + 2, wl)];
        const uint lo = funnel_r(x0, x1, sh), hi = funnel_r(x1, x2, sh);
        return uint4(wid(lo), wid(lo >> 16), wid(hi), wid(hi >> 16));
    }
    const int wb = base >> 1, w0 = i >> 1, wl = (ns - 1) >> 1;
    const uint sh = uint(i & 1) * 16u;
    uint w[5];
    [ForceUnroll] for (int k = 0; k < 5; k++)
        w[k] = b1[wb + min(w0 + k, wl)];
    return uint4(funnel_r(w[0], w[1], sh), funnel_r(w[1], w[2], sh), funnel_r(w[2], w[3], sh), funnel_r(w[3], w[4], sh));
}

// luma vector component to chroma (MAnalyse's mv_to_chroma: half away from zero), s = log2 of the subsampling
int mvc_c(int v, int s) { return s == 0 ? v : (v + ((1 << s) >> 1) - (v < 0 ? 1 : 0)) >> s; }

// sample offset of plane p (0 U, 1 V), sub-sample plane sub
int c_off(G1Args a, int p, int sub)
{
    const int u = sub == 0 ? a.cu0 : (sub == 1 ? a.cu1 : (sub == 2 ? a.cu2 : a.cu3));
    const int v = sub == 0 ? a.cv0 : (sub == 1 ? a.cv1 : (sub == 2 ? a.cv2 : a.cv3));
    return p == 0 ? u : v;
}

uint cscale(G1Args a, uint s) { return a.csh >= 0 ? s >> uint(a.csh) : s << uint(-a.csh); }

// 8 reference chroma samples of plane p, plane index ci at vector 0, at luma vector (vx, vy) (PEL 2: half samples, PEL 4:
// quarter samples; the chroma vector's fraction picks the sub-sample plane, PEL 4: 16 planes cstr samples apart)
uint4 cref<let W16 : bool, let PEL : int>(StructuredBuffer<uint> cr, G1Args a, int p, int ci, int vx, int vy)
{
    int cx = mvc_c(vx, a.cxs), cy = mvc_c(vy, a.cys);
    int sub = 0;
    if (PEL == 4)
    {
        sub = (cx & 3) | ((cy & 3) << 2);
        return cload<W16>(cr, (p == 0 ? a.cu0 : a.cv0) + sub * a.cstr, ci + (cy >> 2) * a.cpitch + (cx >> 2), a.cns);
    }
    if (PEL == 2)
    {
        sub = (cx & 1) | ((cy & 1) << 1);
        cx >>= 1;
        cy >>= 1;
    }
    return cload<W16>(cr, c_off(a, p, sub), ci + cy * a.cpitch + cx, a.cns);
}

// plane index (at vector 0) of chroma row r (0 .. 2R - 1: the U rows, then the V rows; R = 16 >> cys) of the block at
// luma (x0, y0); p: its plane
int crow_i(G1Args a, int x0, int y0, int r, out int p)
{
    return crow_ih(a, x0, y0, r, 16, p);
}

// as crow_i for a block (part) of h luma rows (R = h >> cys)
int crow_ih(G1Args a, int x0, int y0, int r, int h, out int p)
{
    const int R = h >> a.cys;
    p = r >= R ? 1 : 0;
    return a.corg + ((y0 >> a.cys) + r - p * R) * a.cpitch + (x0 >> a.cxs);
}

// one wave per block: lane = one chroma row of 8 samples (lanes 0 .. 2R - 1; 4:2:0: lanes 16 .. 31 idle).
// C4 (4:4:4, chroma rows as wide as the luma rows): lane = one chroma row of 16 samples (U rows 0 .. 15, then V rows),
// the first 8 in s, the second 8 in t; a part 8 luma samples wide has only s.
struct CLane
{
    uint4 s;   // source samples (0 in idle lanes)
    uint4 t;   // C4: source samples 8 .. 15 of the row (0 when the row has only 8)
    int ci, p; // plane index at vector 0, plane
    bool on;
    bool w4;   // the block (part) is 8 luma samples wide: only the first 4 chroma samples count (not with C4)
    bool w16;  // C4: the row has 16 samples (t counts)
};

// the lane's chroma row of the 16x16 block (part) at luma (x0, y0) of which h rows and w columns belong to the block
// (rectangular blocks; h, w <= 0: no part of the block)
CLane clane_of<let W16 : bool, let CH : bool, let C4 : bool>(StructuredBuffer<uint> cs, G1Args a, int x0, int y0, int lane, int h, int w)
{
    CLane c;
    c.s = uint4(0, 0, 0, 0);
    c.t = c.s;
    c.p = 0;
    c.ci = 0;
    c.on = false;
    c.w4 = false;
    c.w16 = false;
    if (V_CH)
    {
        const int hh = min(h, 16);
        c.on = w > 0 && lane < 2 * (max(hh, 0) >> a.cys);
        c.ci = crow_ih(a, x0, y0, lane, max(hh, 1 << a.cys), c.p);
        if (V_C4)
        {
            c.w16 = w >= 16;
            if (c.on)
            {
                c.s = cload<W16>(cs, c_off(a, c.p, 0), c.ci, a.cns);
                if (c.w16)
                    c.t = cload<W16>(cs, c_off(a, c.p, 0), c.ci + 8, a.cns);
            }
        }
        else
        {
            c.w4 = w < 16;
            if (c.on)
            {
                c.s = cload<W16>(cs, c_off(a, c.p, 0), c.ci, a.cns);
                if (c.w4)
                    c.s = uint4(c.s.x, c.s.y, 0, 0);
            }
        }
    }
    return c;
}

// the lane's reference chroma samples at (vx, vy) (0 in idle lanes)
uint4 cref_lane<let W16 : bool, let PEL : int>(StructuredBuffer<uint> cr, G1Args a, CLane c, int vx, int vy)
{
    if (!c.on)
        return uint4(0, 0, 0, 0);
    const uint4 r = cref<W16, PEL>(cr, a, c.p, c.ci, vx, vy);
    return c.w4 ? uint4(r.x, r.y, 0, 0) : r;
}

// C4: the reference samples 8 .. 15 of the lane's chroma row at (vx, vy) (0 in idle lanes and 8-sample rows)
uint4 cref_lane_t<let W16 : bool, let PEL : int>(StructuredBuffer<uint> cr, G1Args a, CLane c, int vx, int vy)
{
    if (!c.on || !c.w16)
        return uint4(0, 0, 0, 0);
    return cref<W16, PEL>(cr, a, c.p, c.ci + 8, vx, vy);
}

// C4: the lane's chroma SAD (not scaled) of both halves of its row, references r (samples 0 .. 7) and q (8 .. 15)
uint csad_lane<let C4 : bool>(CLane c, uint4 r, uint4 q)
{
    uint acc = sad4(c.s, r);
    if (V_C4)
        acc += sad4(c.t, q);
    return acc;
}

// ---- any block geometry (BK 3: the widths 4, 12, 24, 48, 64 and the heights 48 / 64) --------------------------------
// One wave per block without a lane layout of the block: the luma block is cut into units of 8 columns x UR rows (UR 4
// when the height is a multiple of 4, else 2 or 1), unit t in lane t % 32 (at most 4 units per lane: 64x64 has 128); a
// unit only 4 columns wide (the last one of a width 4 or 12) counts its first 4 samples. The chroma rows (the U rows,
// then the V rows) in parts of up to 8 samples, part t in lane t % 32. The source samples are read again for every
// position (no copy in the lanes, which would not fit for 64-wide blocks).

// the rows of a luma unit of the any-geometry layout
int wg_ur(G1Args a) { return (a.bszV & 3) == 0 ? 4 : ((a.bszV & 1) == 0 ? 2 : 1); }

// word k (samples 2k, 2k + 1; the first in the low half) of 8 samples of which the first n count, the others 0
uint keep_w(uint w, int n, int k) { return n >= 2 * k + 2 ? w : (n == 2 * k + 1 ? (w & 0xFFFFu) : 0u); }
uint4 keep_n(uint4 v, int n) { return uint4(keep_w(v.x, n, 0), keep_w(v.y, n, 1), keep_w(v.z, n, 2), keep_w(v.w, n, 3)); }

// the luma part (DCT 0: SAD, else the doubled SATD) of the units first, first + stride, ... of the block at (vx, vy)
// (rb: the block's first sample at vector 0; s4 / s1: the source plane)
uint lsad_w<let W16 : bool, let PEL : int, let DCT : int>(REF_PARAMS, StructuredBuffer<uint4> s4, StructuredBuffer<uint> s1,
    G1Args a, int rb, int first, int stride, int vx, int vy)
{
    const int ur = wg_ur(a), ntx = (a.bsz + 7) >> 3, nt = ntx * (a.bszV / ur);
    uint acc = 0;
    for (int t = first; t < nt; t += stride)
    {
        const int ty = t / ntx, tx = t - ty * ntx;
        const int b = rb + ty * ur * a.pitch + 8 * tx;
        const bool w4 = a.bsz - 8 * tx < 8;
        if (V_DCT != 0)
        {
            // SATD: the height is a multiple of 4 (ur 4); a unit 4 wide transforms its first 4 columns only
            uint4 s[4], r[4];
            [ForceUnroll] for (int i = 0; i < 4; i++)
            {
                s[i] = load8<W16>(s4, s1, b + i * a.pitch, a.ns);
                r[i] = load_ref<W16, PEL>(REF_ARGS, a, b + i * a.pitch, vx, vy);
                if (w4)
                {
                    s[i] = uint4(s[i].x, s[i].y, 0, 0);
                    r[i] = uint4(r[i].x, r[i].y, 0, 0);
                }
            }
            acc += satd_rows4(s[0], s[1], s[2], s[3], r[0], r[1], r[2], r[3]);
        }
        else
        {
            [ForceUnroll] for (int i = 0; i < 4; i++)
                if (i < ur)
                {
                    const uint4 s = load8<W16>(s4, s1, b + i * a.pitch, a.ns);
                    const uint4 r = load_ref<W16, PEL>(REF_ARGS, a, b + i * a.pitch, vx, vy);
                    acc += w4 ? sad2(s, r) : sad4(s, r);
                }
        }
    }
    return acc;
}

// dct 6 .. 10: the mix parts (see mix_lane) of the units first, first + stride, ... of the block at (vx, vy), units of
// 4 rows (the height is a multiple of 4); a unit 4 wide takes its first 4 columns only (the others 0 in both)
uint4 lsad_w_mix<let W16 : bool, let PEL : int>(REF_PARAMS, StructuredBuffer<uint4> s4, StructuredBuffer<uint> s1,
    G1Args a, int rb, int first, int stride, int vx, int vy)
{
    const int ntx = (a.bsz + 7) >> 3, nt = ntx * (a.bszV / 4);
    uint4 acc = uint4(0, 0, 0, 0);
    for (int t = first; t < nt; t += stride)
    {
        const int ty = t / ntx, tx = t - ty * ntx;
        const int b = rb + ty * 4 * a.pitch + 8 * tx;
        const bool w4 = a.bsz - 8 * tx < 8;
        uint4 s[4], r[4];
        [ForceUnroll] for (int i = 0; i < 4; i++)
        {
            s[i] = load8<W16>(s4, s1, b + i * a.pitch, a.ns);
            r[i] = load_ref<W16, PEL>(REF_ARGS, a, b + i * a.pitch, vx, vy);
            if (w4)
            {
                s[i] = uint4(s[i].x, s[i].y, 0, 0);
                r[i] = uint4(r[i].x, r[i].y, 0, 0);
            }
            acc.y += sad4(s[i], r[i]);
            acc.z += lsum8(s[i]);
            acc.w += lsum8(r[i]);
        }
        acc.x += satd_rows4(s[0], s[1], s[2], s[3], r[0], r[1], r[2], r[3]);
    }
    return acc;
}

// the chroma SAD (U + V, not scaled) of the parts first, first + stride, ... of the chroma block of the luma block at
// (x0, y0) at vector (vx, vy)
uint csad_w<let W16 : bool, let PEL : int>(StructuredBuffer<uint> cs, StructuredBuffer<uint> cr, G1Args a, int x0, int y0,
    int first, int stride, int vx, int vy)
{
    const int cw = a.bsz >> a.cxs, chh = a.bszV >> a.cys, ctx = (cw + 7) >> 3, per = ctx * chh;
    uint acc = 0;
    for (int t = first; t < 2 * per; t += stride)
    {
        const int p = t >= per ? 1 : 0, u = t - p * per, row = u / ctx, tx = u - row * ctx;
        const int ci = a.corg + ((y0 >> a.cys) + row) * a.cpitch + (x0 >> a.cxs) + 8 * tx;
        const int n = min(8, cw - 8 * tx);
        acc += sad4(keep_n(cload<W16>(cs, c_off(a, p, 0), ci, a.cns), n), keep_n(cref<W16, PEL>(cr, a, p, ci, vx, vy), n));
    }
    return acc;
}

// ---- 8x8 blocks (BK 2) -----------------------------------------------------------------------------------------------
// An 8x8 block in one wave: lane = one row of 8 samples (row lane & 7); the wave's four lane groups of 8 (lane >> 3)
// evaluate four positions at a time (sums over the group). Chroma (4x4 or 4x8 per plane, 4 samples wide): lane = chroma
// row lane & 7 (4:2:0: U rows 0 .. 3, then V rows); 4:2:2: a second row (lane & 7) + 8 in Q3.c1.

// SAD of the first 4 samples (two words of two 16-bit lanes)
uint sad2(uint4 s, uint4 r) { return sada(sada(0u, s.x, r.x), s.y, r.y); }

// sample index of the lane's samples at vector 0 (16x16 / 32x32: half a row of 8 samples; 8x8: row lane & 7)
int lane_rb<let BK : int>(G1Args a, int x0, int y0, int lane)
{
    if (BK == 2)
        return a.org + (y0 + (lane & 7)) * a.pitch + x0;
    if (BK == 3)
        return a.org + y0 * a.pitch + x0; // any geometry: the block's first sample (every lane)
    return a.org + (y0 + (lane >> 1)) * a.pitch + x0 + (lane & 1) * 8;
}

// plane index (at vector 0) of chroma row r (0 .. 2R - 1, R = bszV >> cys) of the 8-wide block at luma (x0, y0); p: its
// plane
int crow_i8(G1Args a, int x0, int y0, int r, out int p)
{
    const int R = max(a.bszV >> a.cys, 1);
    p = r >= R ? 1 : 0;
    return a.corg + ((y0 >> a.cys) + r - p * R) * a.cpitch + (x0 >> a.cxs);
}

// the lane's chroma row (lane & 7) + 8 * k of an 8x8 block (samples 4 .. 7 zero, C4: 8 samples; off past the block's
// rows)
CLane clane8_of<let W16 : bool, let CH : bool, let C4 : bool>(StructuredBuffer<uint> cs, G1Args a, int x0, int y0, int lane, int k)
{
    CLane c;
    c.s = uint4(0, 0, 0, 0);
    c.t = c.s;
    c.p = 0;
    c.ci = 0;
    c.on = false;
    c.w4 = false;
    c.w16 = false;
    if (V_CH)
    {
        const int r = (lane & 7) + 8 * k;
        c.on = r < 2 * (a.bszV >> a.cys);
        c.ci = crow_i8(a, x0, y0, r, c.p);
        if (c.on)
        {
            const uint4 v = cload<W16>(cs, c_off(a, c.p, 0), c.ci, a.cns);
            c.s = V_C4 ? v : uint4(v.x, v.y, 0, 0); // C4: chroma rows of 8 samples
        }
    }
    return c;
}

// the lane's source chroma of the one-wave-per-block functions
CLane clane_bk<let W16 : bool, let CH : bool, let BK : int, let C4 : bool>(StructuredBuffer<uint> cs, G1Args a, int x0, int y0, int lane)
{
    if (BK == 2)
        return clane8_of<W16, CH, C4>(cs, a, x0, y0, lane, 0);
    if (BK == 3)
        return clane_of<W16, false, C4>(cs, a, x0, y0, lane, 0, 0); // unused: BK 3 reads the chroma per position
    return clane_of<W16, CH, C4>(cs, a, x0, y0, lane, a.bszV, a.bsz);
}

// the scaled chroma SAD of the block at luma (x0, y0) at vector (vx, vy) by one thread
uint csad_1<let W16 : bool, let PEL : int, let BK : int, let C4 : bool>(StructuredBuffer<uint> cs, StructuredBuffer<uint> cr, G1Args a,
    int x0, int y0, int vx, int vy)
{
    if (BK == 3)
        return cscale(a, csad_w<W16, PEL>(cs, cr, a, x0, y0, 0, 1, vx, vy));
    uint acc = 0;
    if (BK == 2)
    {
        // 8x8: the chroma rows of 4 samples (C4: 8)
        for (int r = 0; r < 2 * (a.bszV >> a.cys); r++)
        {
            int p;
            const int ci = crow_i8(a, x0, y0, r, p);
            if (V_C4)
                acc += sad4(cload<W16>(cs, c_off(a, p, 0), ci, a.cns), cref<W16, PEL>(cr, a, p, ci, vx, vy));
            else
                acc += sad2(cload<W16>(cs, c_off(a, p, 0), ci, a.cns), cref<W16, PEL>(cr, a, p, ci, vx, vy));
        }
        return cscale(a, acc);
    }
    [ForceUnroll] for (int k = 0; k < (BK == 1 ? 4 : 1); k++) // BK 1: the four 16x16 quadrants
    {
        // the quadrant's rows and columns inside the block (rectangular blocks: parts of quadrants, 8 or 16 wide)
        const int hq = min(16, a.bszV - 16 * (k >> 1)), wq = a.bsz - 16 * (k & 1);
        if (hq <= 0 || wq <= 0)
            continue;
        const int xq = x0 + 16 * (k & 1), yq = y0 + 16 * (k >> 1), n = 2 * (hq >> a.cys);
        for (int r = 0; r < n; r++)
        {
            int p;
            const int ci = crow_ih(a, xq, yq, r, hq, p);
            const uint4 s = cload<W16>(cs, c_off(a, p, 0), ci, a.cns), q = cref<W16, PEL>(cr, a, p, ci, vx, vy);
            if (V_C4)
            {
                // rows of wq samples: 8 or 16
                acc += sad4(s, q);
                if (wq >= 16)
                    acc += sad4(cload<W16>(cs, c_off(a, p, 0), ci + 8, a.cns), cref<W16, PEL>(cr, a, p, ci + 8, vx, vy));
            }
            else
                acc += wq < 16 ? sad2(s, q) : sad4(s, q);
        }
    }
    return cscale(a, acc);
}

// the scaled chroma SAD of the block at luma (x0, y0) at vector (vx, vy) (pel 1) by the block's 4 consecutive threads
// (part 0..3: a quarter of the rows each), in all 4
uint csad_q<let W16 : bool>(StructuredBuffer<uint> cs, StructuredBuffer<uint> cr, G1Args a, int x0, int y0, int part,
    int vx, int vy)
{
    uint acc = 0;
    const int n = (16 >> a.cys) >> 1; // rows per thread: 4 (4:2:0) or 8 (4:2:2)
    for (int k = 0; k < n; k++)
    {
        int p;
        const int ci = crow_i(a, x0, y0, part * n + k, p);
        acc += sad4(cload<W16>(cs, c_off(a, p, 0), ci, a.cns), cref<W16, 1>(cr, a, p, ci, vx, vy));
    }
    acc += wave_xor(acc, 1);
    acc += wave_xor(acc, 2);
    return cscale(a, acc);
}

// U + V SAD (not scaled) of the chroma cell of the 8x8 luma cell at luma (x, y) at vector (vx, vy) (pel 1), one thread
// (chroma cell 4x4 or 4x8: the first 4 samples of each row)
uint csad_cell<let W16 : bool>(StructuredBuffer<uint> cs, StructuredBuffer<uint> cr, G1Args a, int x, int y, int vx, int vy)
{
    uint acc = 0;
    const int n = 8 >> a.cys, cx = mvc_c(vx, a.cxs), cy = mvc_c(vy, a.cys);
    for (int p = 0; p < 2; p++)
        for (int k = 0; k < n; k++)
        {
            const int ci = a.corg + ((y >> a.cys) + k) * a.cpitch + (x >> a.cxs);
            const int o = c_off(a, p, 0);
            const uint4 s = cload<W16>(cs, o, ci, a.cns), r = cload<W16>(cr, o, ci + cy * a.cpitch + cx, a.cns);
            acc = sada(sada(acc, s.x, r.x), s.y, r.y);
        }
    return acc;
}

// ---- 32x32 blocks (the B32 kernels) ----------------------------------------------------------------------------------
// A 32x32 block is four 16x16 quadrants, each with the lane layout of a 16x16 block (lane = 8 samples of a half row;
// chroma: one chroma row of the quadrant). Quadrant 0 is the lane's s / cl, Q3 holds quadrants 1 (x + 16), 2 (y + 16)
// and 3 (x + 16, y + 16). The SAD of a position sums the four quadrants (chroma: the four chroma quadrants, then the
// shift, as the chroma block of the whole block). 8x8 (BK 2): c1 = the lane's second chroma row (4:2:2). Else unused.
// m0 .. m3: the lane's luma SAD masks (all ones or 0) of quadrants 0 .. 3 (16x16 / 8x8: m0 of the block): 0 where the
// lane's samples lie outside a rectangular block (blksizeV != blksize, or 8x16 / 16x32 / 8x32 in the wider layouts)
struct Q3
{
    uint4 s1, s2, s3;
    CLane c1, c2, c3;
    uint m0, m1, m2, m3;
    bool d2; // BK 0 blocks of at most 8 rows in a one-wave-per-block search: both half waves hold the block (eval_d2)
    int x0, y0; // the block's luma position (BK 3)
};

uint lmask(bool on) { return on ? 0xFFFFFFFFu : 0u; }

Q3 q3_of<let W16 : bool, let CH : bool, let BK : int, let C4 : bool>(StructuredBuffer<uint4> s4, StructuredBuffer<uint> s1,
    StructuredBuffer<uint> cs, G1Args a, int rb, int x0, int y0, int lane)
{
    Q3 q;
    q.s1 = uint4(0, 0, 0, 0);
    q.s2 = q.s1;
    q.s3 = q.s1;
    q.c1 = clane_of<W16, false, C4>(cs, a, x0, y0, lane, 0, 0);
    q.c2 = q.c1;
    q.c3 = q.c1;
    // the lane's sample offset in the block (quadrant 0)
    const int xo = BK == 2 ? 0 : 8 * (lane & 1), yo = BK == 2 ? (lane & 7) : (lane >> 1);
    q.m0 = lmask(xo < a.bsz && yo < a.bszV);
    q.m1 = 0u;
    q.m2 = 0u;
    q.m3 = 0u;
    q.d2 = false;
    q.x0 = x0;
    q.y0 = y0;
    if (BK == 2)
        q.c1 = clane8_of<W16, CH, C4>(cs, a, x0, y0, lane, 1);
    if (BK == 1)
    {
        const int d = 16 * a.pitch;
        q.s1 = load8<W16>(s4, s1, rb + 16, a.ns);
        q.s2 = load8<W16>(s4, s1, rb + d, a.ns);
        q.s3 = load8<W16>(s4, s1, rb + d + 16, a.ns);
        q.c1 = clane_of<W16, CH, C4>(cs, a, x0 + 16, y0, lane, a.bszV, a.bsz - 16);
        q.c2 = clane_of<W16, CH, C4>(cs, a, x0, y0 + 16, lane, a.bszV - 16, a.bsz);
        q.c3 = clane_of<W16, CH, C4>(cs, a, x0 + 16, y0 + 16, lane, a.bszV - 16, a.bsz - 16);
        q.m1 = lmask(xo + 16 < a.bsz && yo < a.bszV);
        q.m2 = lmask(xo < a.bsz && yo + 16 < a.bszV);
        q.m3 = lmask(xo + 16 < a.bsz && yo + 16 < a.bszV);
    }
    return q;
}

// the lane's luma SAD of the four quadrants at (vx, vy)
uint lsad_b32<let W16 : bool, let PEL : int, let DCT : int>(REF_PARAMS, G1Args a, int rb, uint4 s, Q3 q, int vx, int vy)
{
    const int d = 16 * a.pitch;
    if (V_DCT != 0)
    {
        // SATD: wave operations in every lane, so every quadrant (masked)
        return (satd_lane<2>(s, load_ref<W16, PEL>(REF_ARGS, a, rb, vx, vy)) & q.m0)
            + (satd_lane<2>(q.s1, load_ref<W16, PEL>(REF_ARGS, a, rb + 16, vx, vy)) & q.m1)
            + (satd_lane<2>(q.s2, load_ref<W16, PEL>(REF_ARGS, a, rb + d, vx, vy)) & q.m2)
            + (satd_lane<2>(q.s3, load_ref<W16, PEL>(REF_ARGS, a, rb + d + 16, vx, vy)) & q.m3);
    }
    // quadrants outside a rectangular block: no loads (uniform over the wave for 32x16 / 16x32)
    uint acc = sad4(s, load_ref<W16, PEL>(REF_ARGS, a, rb, vx, vy)) & q.m0;
    if (q.m1 != 0u)
        acc += sad4(q.s1, load_ref<W16, PEL>(REF_ARGS, a, rb + 16, vx, vy));
    if (q.m2 != 0u)
        acc += sad4(q.s2, load_ref<W16, PEL>(REF_ARGS, a, rb + d, vx, vy));
    if (q.m3 != 0u)
        acc += sad4(q.s3, load_ref<W16, PEL>(REF_ARGS, a, rb + d + 16, vx, vy));
    return acc;
}

// dct 6 .. 10: the lane's mix parts of the four quadrants at (vx, vy) (wave operations: every quadrant, masked)
uint4 lsad_b32_mix<let W16 : bool, let PEL : int>(REF_PARAMS, G1Args a, int rb, uint4 s, Q3 q, int vx, int vy)
{
    const int d = 16 * a.pitch;
    return mix_mask(mix_lane<2>(s, load_ref<W16, PEL>(REF_ARGS, a, rb, vx, vy)), q.m0)
        + mix_mask(mix_lane<2>(q.s1, load_ref<W16, PEL>(REF_ARGS, a, rb + 16, vx, vy)), q.m1)
        + mix_mask(mix_lane<2>(q.s2, load_ref<W16, PEL>(REF_ARGS, a, rb + d, vx, vy)), q.m2)
        + mix_mask(mix_lane<2>(q.s3, load_ref<W16, PEL>(REF_ARGS, a, rb + d + 16, vx, vy)), q.m3);
}

// the lane's chroma SAD (U + V, not scaled) of the four chroma quadrants at (vx, vy)
uint lcsad_b32<let W16 : bool, let PEL : int, let C4 : bool>(StructuredBuffer<uint> cr, G1Args a, CLane cl, Q3 q, int vx, int vy)
{
    if (V_C4)
        return csad_lane<true>(cl, cref_lane<W16, PEL>(cr, a, cl, vx, vy), cref_lane_t<W16, PEL>(cr, a, cl, vx, vy))
            + csad_lane<true>(q.c1, cref_lane<W16, PEL>(cr, a, q.c1, vx, vy), cref_lane_t<W16, PEL>(cr, a, q.c1, vx, vy))
            + csad_lane<true>(q.c2, cref_lane<W16, PEL>(cr, a, q.c2, vx, vy), cref_lane_t<W16, PEL>(cr, a, q.c2, vx, vy))
            + csad_lane<true>(q.c3, cref_lane<W16, PEL>(cr, a, q.c3, vx, vy), cref_lane_t<W16, PEL>(cr, a, q.c3, vx, vy));
    return sad4(cl.s, cref_lane<W16, PEL>(cr, a, cl, vx, vy)) + sad4(q.c1.s, cref_lane<W16, PEL>(cr, a, q.c1, vx, vy))
        + sad4(q.c2.s, cref_lane<W16, PEL>(cr, a, q.c2, vx, vy)) + sad4(q.c3.s, cref_lane<W16, PEL>(cr, a, q.c3, vx, vy));
}

// the chroma arguments of the one-wave-per-block functions (CH false: unused; Q3: the B32 quadrants 1 .. 3); s4 / s1 /
// cs: the source luma plane and the source super buffer (read by the any-geometry layout BK 3 only)
#define CREF_PARAMS StructuredBuffer<uint> cr, CLane cl, Q3 qq, StructuredBuffer<uint4> s4, StructuredBuffer<uint> s1, \
    StructuredBuffer<uint> cs
#define CREF_ARGS cr, cl, qq, s4, s1, cs

// B32: eval_group8 of a 32x32 block, up to N positions (bit mask m): lane SADs first, then the wave sums
void eval_b32<let W16 : bool, let PEL : int, let CH : bool, let N : int, let DCT : int, let C4 : bool>(REF_PARAMS, CREF_PARAMS, G1Args a, int rb,
    uint4 s, int qx[N], int qy[N], uint m, BCtx bc, inout uint64_t best, inout uint bsad)
{
    if (V_DCT != 0 && mix_on(a))
    {
        // dct 6 .. 10: one position at a time (four sums each)
        [ForceUnroll] for (int j = 0; j < N; j++)
            if (((m >> j) & 1u) != 0)
            {
                uint sad = mix_fin(a, mix_sum(a, lsad_b32_mix<W16, PEL>(REF_ARGS, a, rb, s, qq, qx[j], qy[j])));
                if (V_CH)
                    sad += cscale(a, uint(wave_sum(int(lcsad_b32<W16, PEL, C4>(cr, a, cl, qq, qx[j], qy[j])))));
                const uint64_t k = cost_key(a, bc, sad, qx[j], qy[j]);
                if (k < best)
                {
                    best = k;
                    bsad = sad;
                }
            }
        return;
    }
    uint ls[N], lc[N];
    [ForceUnroll] for (int j = 0; j < N; j++)
    {
        ls[j] = 0;
        lc[j] = 0;
        if (((m >> j) & 1u) != 0)
        {
            ls[j] = lsad_b32<W16, PEL, DCT>(REF_ARGS, a, rb, s, qq, qx[j], qy[j]);
            if (V_CH)
                lc[j] = lcsad_b32<W16, PEL, C4>(cr, a, cl, qq, qx[j], qy[j]);
        }
    }
    [ForceUnroll] for (int j = 0; j < N; j++)
        if (((m >> j) & 1u) != 0)
        {
            uint sad = luma_fin<DCT>(uint(wave_sum(int(ls[j]))));
            if (V_CH)
                sad += cscale(a, uint(wave_sum(int(lc[j]))));
            const uint64_t k = cost_key(a, bc, sad, qx[j], qy[j]);
            if (k < best)
            {
                best = k;
                bsad = sad;
            }
        }
}

// BK 2: eval_group8 of an 8x8 block, up to N positions (bit mask m): four positions per round, one per lane
// group of 8 (lane = one row), sums over the group, then each position's sums from its group's first lane
void eval_b8<let W16 : bool, let PEL : int, let CH : bool, let N : int, let DCT : int, let C4 : bool>(REF_PARAMS, CREF_PARAMS, G1Args a, int rb,
    uint4 s, int qx[N], int qy[N], uint m, BCtx bc, inout uint64_t best, inout uint bsad)
{
    const int g = wave_lane() >> 3;
    [ForceUnroll] for (int rr = 0; rr < (N + 3) / 4; rr++)
    {
        int vx = 0, vy = 0;
        bool on = false;
        [ForceUnroll] for (int jj = 0; jj < 4; jj++)
            if (rr * 4 + jj < N && g == jj)
            {
                vx = qx[rr * 4 + jj];
                vy = qy[rr * 4 + jj];
                on = ((m >> (rr * 4 + jj)) & 1u) != 0;
            }
        uint ls = 0, lc = 0;
        uint4 rs = s; // SATD: the lane's reference samples (a lane group without a position: its own, difference 0)
        if (on)
        {
            if (V_DCT == 0)
                ls = sad4(s, load_ref<W16, PEL>(REF_ARGS, a, rb, vx, vy)) & qq.m0;
            else
                rs = load_ref<W16, PEL>(REF_ARGS, a, rb, vx, vy);
            if (V_CH && V_C4)
            {
                // chroma rows of 8 samples
                if (cl.on)
                    lc = sad4(cl.s, cref<W16, PEL>(cr, a, cl.p, cl.ci, vx, vy));
                if (qq.c1.on)
                    lc += sad4(qq.c1.s, cref<W16, PEL>(cr, a, qq.c1.p, qq.c1.ci, vx, vy));
            }
            else if (V_CH)
            {
                if (cl.on)
                    lc = sad2(cl.s, cref<W16, PEL>(cr, a, cl.p, cl.ci, vx, vy));
                if (qq.c1.on)
                    lc += sad2(qq.c1.s, cref<W16, PEL>(cr, a, qq.c1.p, qq.c1.ci, vx, vy));
            }
        }
        // SATD outside the branch (wave operations in every lane; rows at lane distance 1 inside a lane group)
        // (dct 6 .. 10: the mix parts, summed over the lane group here)
        uint4 lm = uint4(0, 0, 0, 0);
        if (V_DCT != 0 && mix_on(a))
            lm = mix_xsum<3>(mix_mask(mix_lane<1>(s, rs), qq.m0));
        else if (V_DCT != 0)
            ls = satd_lane<1>(s, rs) & qq.m0;
        [ForceUnroll] for (int d = 1; d < 8; d <<= 1)
        {
            ls += wave_xor(ls, d);
            if (V_CH)
                lc += wave_xor(lc, d);
        }
        [ForceUnroll] for (int jj = 0; jj < 4; jj++)
        {
            const int j = rr * 4 + jj;
            if (j < N && ((m >> j) & 1u) != 0)
            {
                uint sad = luma_fin<DCT>(wave_read(ls, jj * 8));
                if (V_DCT != 0 && mix_on(a))
                    sad = mix_fin(a, uint4(wave_read(lm.x, jj * 8), wave_read(lm.y, jj * 8), wave_read(lm.z, jj * 8),
                        wave_read(lm.w, jj * 8)));
                if (V_CH)
                    sad += cscale(a, wave_read(lc, jj * 8));
                const uint64_t k = cost_key(a, bc, sad, qx[j], qy[j]);
                if (k < best)
                {
                    best = k;
                    bsad = sad;
                }
            }
        }
    }
}

// BK 0 blocks of at most 8 rows (16x8, 16x4, 16x2; qq.d2): the block's lanes 0 .. 15 and their copy in lanes 16 .. 31
// (lane ^ 16 holds the same samples); eval_group8 of up to N positions (bit mask m) two at a time, one per
// half wave (position 2 * round + half), sums over the half, each position's sums from its half's first lane. The
// sums, the keys and their order (position 0, 1, ..) are those of the whole-wave form.
void eval_d2<let W16 : bool, let PEL : int, let CH : bool, let N : int, let DCT : int, let C4 : bool>(REF_PARAMS, CREF_PARAMS, G1Args a, int rb,
    uint4 s, int qx[N], int qy[N], uint m, BCtx bc, inout uint64_t best, inout uint bsad)
{
    const int g = wave_lane() >> 4;
    // rounds: (N + 1) / 2 (the arrays hold N; the rest unused)
    uint4 r[N], rc[N], rt[N];
    bool on[N];
    [ForceUnroll] for (int rr = 0; rr < (N + 1) / 2; rr++)
    {
        int vx = 0, vy = 0;
        on[rr] = false;
        [ForceUnroll] for (int h = 0; h < 2; h++)
            if (rr * 2 + h < N && g == h)
            {
                vx = qx[rr * 2 + h];
                vy = qy[rr * 2 + h];
                on[rr] = ((m >> (rr * 2 + h)) & 1u) != 0;
            }
        // SATD: a half without a position takes its own samples (difference 0)
        r[rr] = s;
        rc[rr] = uint4(0, 0, 0, 0);
        rt[rr] = rc[rr];
        if (on[rr])
        {
            r[rr] = load_ref<W16, PEL>(REF_ARGS, a, rb, vx, vy);
            if (V_CH)
                rc[rr] = cref_lane<W16, PEL>(cr, a, cl, vx, vy);
            if (V_CH && V_C4)
                rt[rr] = cref_lane_t<W16, PEL>(cr, a, cl, vx, vy);
        }
    }
    [ForceUnroll] for (int rr = 0; rr < (N + 1) / 2; rr++)
    {
        // SATD outside the branch (wave operations in every lane; rows at lane distance 2 inside a half)
        // (dct 6 .. 10: the mix parts, summed over the half here)
        const bool mx = V_DCT != 0 && mix_on(a);
        uint4 lm = uint4(0, 0, 0, 0);
        if (mx)
            lm = mix_xsum<4>(mix_mask(mix_lane<2>(s, r[rr]), qq.m0));
        uint ls = 0, lc = 0;
        if (!mx)
            ls = luma_lane<DCT, 2>(s, r[rr]) & qq.m0;
        if (!on[rr])
            ls = 0;
        if (V_CH && on[rr])
            lc = csad_lane<C4>(cl, rc[rr], rt[rr]);
        [ForceUnroll] for (int d = 1; d < 16; d <<= 1)
        {
            ls += wave_xor(ls, d);
            if (V_CH)
                lc += wave_xor(lc, d);
        }
        [ForceUnroll] for (int h = 0; h < 2; h++)
        {
            const int j = rr * 2 + h;
            if (j < N && ((m >> j) & 1u) != 0)
            {
                uint sad = luma_fin<DCT>(wave_read(ls, h * 16));
                if (mx)
                    sad = mix_fin(a, uint4(wave_read(lm.x, h * 16), wave_read(lm.y, h * 16), wave_read(lm.z, h * 16),
                        wave_read(lm.w, h * 16)));
                if (V_CH)
                    sad += cscale(a, wave_read(lc, h * 16));
                const uint64_t k = cost_key(a, bc, sad, qx[j], qy[j]);
                if (k < best)
                {
                    best = k;
                    bsad = sad;
                }
            }
        }
    }
}

static const int GB = 8; // positions in flight per wave of the one-wave-per-block searches (fewer round trips)
static const int GH = 4; // positions whose loads are in flight at once in eval_group8's 16x16 path

// BK 3 (any geometry): eval_group8 of a block, up to N positions (bit mask m): lane parts first, then the
// wave sums (rb: the block's first sample at vector 0)
void eval_w<let W16 : bool, let PEL : int, let CH : bool, let N : int, let DCT : int>(REF_PARAMS, CREF_PARAMS, G1Args a, int rb,
    int qx[N], int qy[N], uint m, BCtx bc, inout uint64_t best, inout uint bsad)
{
    const int lane = wave_lane();
    if (V_DCT != 0 && mix_on(a))
    {
        // dct 6 .. 10: one position at a time (four sums each)
        [ForceUnroll] for (int j = 0; j < N; j++)
            if (((m >> j) & 1u) != 0)
            {
                uint sad = mix_fin(a, mix_sum(a, lsad_w_mix<W16, PEL>(REF_ARGS, s4, s1, a, rb, lane, 32, qx[j], qy[j])));
                if (V_CH)
                    sad += cscale(a, uint(wave_sum(int(csad_w<W16, PEL>(cs, cr, a, qq.x0, qq.y0, lane, 32, qx[j], qy[j])))));
                const uint64_t k = cost_key(a, bc, sad, qx[j], qy[j]);
                if (k < best)
                {
                    best = k;
                    bsad = sad;
                }
            }
        return;
    }
    uint ls[N], lc[N];
    [ForceUnroll] for (int j = 0; j < N; j++)
    {
        ls[j] = 0;
        lc[j] = 0;
        if (((m >> j) & 1u) != 0)
        {
            ls[j] = lsad_w<W16, PEL, DCT>(REF_ARGS, s4, s1, a, rb, lane, 32, qx[j], qy[j]);
            if (V_CH)
                lc[j] = csad_w<W16, PEL>(cs, cr, a, qq.x0, qq.y0, lane, 32, qx[j], qy[j]);
        }
    }
    [ForceUnroll] for (int j = 0; j < N; j++)
        if (((m >> j) & 1u) != 0)
        {
            uint sad = luma_fin<DCT>(uint(wave_sum(int(ls[j]))));
            if (V_CH)
                sad += cscale(a, uint(wave_sum(int(lc[j]))));
            const uint64_t k = cost_key(a, bc, sad, qx[j], qy[j]);
            if (k < best)
            {
                best = k;
                bsad = sad;
            }
        }
}

// one wave per block, lane = half a row (8 samples): up to GB positions (bit mask m, the same in every lane of the
// wave), loads first, then SAD sums over the wave and keys. rb: sample index of the lane's samples at vector 0.
void eval_group8<let W16 : bool, let PEL : int, let CH : bool, let BK : int, let DCT : int, let C4 : bool>(REF_PARAMS, CREF_PARAMS, G1Args a, int rb, uint4 s,
    int qx[GB], int qy[GB], uint m, BCtx bc, inout uint64_t best, inout uint bsad)
{
    if (BK == 1)
    {
        eval_b32<W16, PEL, CH, GB, DCT, C4>(REF_ARGS, CREF_ARGS, a, rb, s, qx, qy, m, bc, best, bsad);
        return;
    }
    if (BK == 2)
    {
        eval_b8<W16, PEL, CH, GB, DCT, C4>(REF_ARGS, CREF_ARGS, a, rb, s, qx, qy, m, bc, best, bsad);
        return;
    }
    if (BK == 3)
    {
        eval_w<W16, PEL, CH, GB, DCT>(REF_ARGS, CREF_ARGS, a, rb, qx, qy, m, bc, best, bsad);
        return;
    }
    if (qq.d2)
    {
        eval_d2<W16, PEL, CH, GB, DCT, C4>(REF_ARGS, CREF_ARGS, a, rb, s, qx, qy, m, bc, best, bsad);
        return;
    }
    // two halves of GH positions: the loads of all GB positions at once kept too many registers live inside the walk
    // loop of cand_search (half the blocks per SM); same positions, same order, same keys
    [ForceUnroll] for (int h = 0; h < GB; h += GH)
    {
        uint4 r[GH], rc[GH], rt[GH];
        [ForceUnroll] for (int i = 0; i < GH; i++)
        {
            const int j = h + i;
            r[i] = uint4(0, 0, 0, 0);
            rc[i] = uint4(0, 0, 0, 0);
            rt[i] = rc[i];
            if (((m >> j) & 1u) != 0)
            {
                r[i] = load_ref<W16, PEL>(REF_ARGS, a, rb, qx[j], qy[j]);
                if (V_CH)
                    rc[i] = cref_lane<W16, PEL>(cr, a, cl, qx[j], qy[j]);
                if (V_CH && V_C4)
                    rt[i] = cref_lane_t<W16, PEL>(cr, a, cl, qx[j], qy[j]);
            }
        }
        [ForceUnroll] for (int i = 0; i < GH; i++)
        {
            const int j = h + i;
            if (((m >> j) & 1u) != 0)
            {
                uint sad = luma_wave<DCT, 2>(a, s, r[i], qq.m0);
                if (V_CH)
                    sad += cscale(a, uint(wave_sum(int(csad_lane<C4>(cl, rc[i], rt[i])))));
                const uint64_t k = cost_key(a, bc, sad, qx[j], qy[j]);
                if (k < best)
                {
                    best = k;
                    bsad = sad;
                }
            }
        }
    }
}

// the radius-2 hexagon, direction d = 0..5: (-2, 0), (-1, 2), (1, 2), (2, 0), (1, -2), (-1, -2) (selects, no table:
// a table with a dynamic index would go to local memory)
int hex_dx(int d) { return d == 0 ? -2 : (d == 3 ? 2 : ((d == 2 || d == 4) ? 1 : -1)); }
int hex_dy(int d) { return (d == 0 || d == 3) ? 0 : ((d == 1 || d == 2) ? 2 : -2); }
// the direction of a hexagon point (dx, dy)
int hex_dir(int dx, int dy) { return dx == -2 ? 0 : (dx == 2 ? 3 : (dy > 0 ? (dx < 0 ? 1 : 2) : (dx > 0 ? 4 : 5))); }

// the 16 points of the big hexagon of the UMH search (radius 4, scaled by the ring)
int hex4_dx(int j) { return j < 5 ? -4 : (j < 10 ? 4 : (j < 13 ? 2 - 2 * (j - 10) : -2 + 2 * (j - 13))); }
int hex4_dy(int j) { return j < 5 ? 2 - j : (j < 10 ? j - 7 : (j < 13 ? (j == 11 ? 4 : 3) : (j == 14 ? -4 : -3))); }

// The UMH pattern of radius R around a fixed centre (search type 5 before its hexagon walk of radius R, and the
// rescue around zero): the uneven cross (odd distances below R: -1, +1, -3, +3 .. along x, then +1, -1, +3, -3 ..
// along y) and the big hexagons of rings 1 .. max(1, R / 4). Positions are independent of each other (all around the
// same centre), so they can be evaluated in any order / in parallel. umh_np: the count, umh_off: offset of position q.
int umh_np(int R) { return 4 * (R / 2) + 16 * max(1, R / 4); }
int2 umh_off(int q, int R)
{
    const int nc = R / 2;
    int vx = 0, vy = 0;
    if (q < 2 * nc)
        vx = (q & 1) != 0 ? 2 * (q >> 1) + 1 : -(2 * (q >> 1) + 1);
    else if (q < 4 * nc)
    {
        const int k = q - 2 * nc;
        vy = (k & 1) != 0 ? -(2 * (k >> 1) + 1) : 2 * (k >> 1) + 1;
    }
    else
    {
        const int k = q - 4 * nc, i = k / 16 + 1, j = k - (k / 16) * 16;
        vx = hex4_dx(j) * i;
        vy = hex4_dy(j) * i;
    }
    return int2(vx, vy);
}

// the hexagon walk of types 4 (and 5 after its UMH pattern), radius > 1; else a box
bool hex_walk(G1Args a) { return (a.st == 4 || a.st == 5) && a.rad > 1; }

// the fixed patterns around the best vector so far (types 5, 6, 7): type 5 the UMH pattern of radius rad, type 6 / 7
// the horizontal / vertical line +-1 .. +-rad (-1, +1, -2, +2 ..); all positions independent (one centre)
bool pat_type(G1Args a) { return a.st >= 5; }
int pat_np(G1Args a) { return a.st == 5 ? umh_np(a.rad) : 2 * a.rad; }
int2 pat_off(G1Args a, int q)
{
    if (a.st == 5)
        return umh_off(q, a.rad);
    const int d = (q >> 1) + 1, v = (q & 1) != 0 ? d : -d;
    return a.st == 6 ? int2(v, 0) : int2(0, v);
}

// the coarsest level: the search from zero by one wave (all types but the exhaustive box: type 3, type 4 radius 1)
bool top_wave(G1Args a) { return !(a.st == 3 || (a.st == 4 && a.rad <= 1)); }

// The step searches (types 0, 1, 2): a sequence of steps, each tests up to 8 positions (ps_off, z = 0: none) around
// the best vector so far; ps_next takes whether the step improved and the move of the best. len 0: done.
//   type 0: ph 0 +-len along x, ph 1 on along x (dir: the side) while it improves, ph 2 / 3 the same along y; then
//     len / 2.
//   type 1: the 8 neighbours at distance len, then len - 1.
//   type 2 (diamond; dir bits 1 right, 2 left, 4 down, 8 up): ph 0 the axis points of dir (15 at the start of a len);
//     a move: ph 1 the two points across it, then ph 0 with the move's direction; no move: ph 2 the diagonals implied
//     by dir; a move: ph 0 with its direction, else len / 2.
static const int PS_CAP = 1024; // steps per block at most (a guard; walks end long before)
struct PS
{
    int st, len, ph, dir;
};
PS ps_init(G1Args a)
{
    PS p;
    p.st = a.st;
    p.len = a.st < 3 ? a.rad : 0;
    p.ph = 0;
    p.dir = a.st == 2 ? 15 : 0;
    return p;
}
int ps_np(PS p) { return p.st == 1 ? 8 : (p.st == 0 ? ((p.ph & 1) != 0 ? 1 : 2) : (p.ph == 1 ? 2 : 4)); }
// the diagonals tested after a step without a move, by the last direction: bit 0 (+, +), 1 (-, +), 2 (+, -), 3 (-, -)
int diag_mask(int d)
{
    return d == 1 ? 5 : (d == 2 ? 10 : (d == 4 ? 3 : (d == 8 ? 12 : (d == 5 ? 7 : (d == 6 ? 11 : (d == 9 ? 13
        : (d == 10 ? 14 : 15)))))));
}
int dir_bits(int dx, int dy) { return (dx > 0 ? 1 : 0) | (dx < 0 ? 2 : 0) | (dy > 0 ? 4 : 0) | (dy < 0 ? 8 : 0); }
int3 ps_off(PS p, int j)
{
    const int L = p.len;
    if (p.st == 1)
    {
        const int q = j + (j >= 4 ? 1 : 0); // 0..8 without the centre 4
        return int3((q - (q / 3) * 3 - 1) * L, (q / 3 - 1) * L, j < 8 ? 1 : 0);
    }
    if (p.st == 0)
    {
        if ((p.ph & 1) != 0)
            return int3(p.ph == 1 ? p.dir * L : 0, p.ph == 3 ? p.dir * L : 0, j < 1 ? 1 : 0);
        const int v = j == 0 ? -L : L;
        return int3(p.ph == 0 ? v : 0, p.ph == 2 ? v : 0, j < 2 ? 1 : 0);
    }
    if (p.ph == 0)
        return int3(j == 0 ? L : (j == 1 ? -L : 0), j == 2 ? L : (j == 3 ? -L : 0),
            (j < 4 && ((p.dir >> j) & 1) != 0) ? 1 : 0);
    if (p.ph == 1)
    {
        const int v = j == 0 ? L : -L;
        return (p.dir & 3) != 0 ? int3(0, v, j < 2 ? 1 : 0) : int3(v, 0, j < 2 ? 1 : 0);
    }
    return int3((j & 1) != 0 ? -L : L, (j & 2) != 0 ? -L : L, (j < 4 && ((diag_mask(p.dir) >> j) & 1) != 0) ? 1 : 0);
}
void ps_next(inout PS p, bool imp, int dx, int dy)
{
    if (p.st == 1)
    {
        p.len--;
        return;
    }
    if (p.st == 0)
    {
        if (p.ph == 0 || p.ph == 2)
        {
            if (imp)
            {
                p.dir = (p.ph == 0 ? dx : dy) > 0 ? 1 : -1;
                p.ph++;
            }
            else if (p.ph == 0)
                p.ph = 2;
            else
            {
                p.len /= 2;
                p.ph = 0;
            }
        }
        else if (!imp)
        {
            if (p.ph == 1)
                p.ph = 2;
            else
            {
                p.len /= 2;
                p.ph = 0;
            }
        }
        return;
    }
    if (p.ph == 0)
    {
        if (imp)
        {
            p.dir = dir_bits(dx, dy);
            p.ph = 1;
        }
        else
            p.ph = 2;
    }
    else if (p.ph == 1)
    {
        if (imp)
            p.dir = dir_bits(dx, dy);
        p.ph = 0;
    }
    else if (imp)
    {
        p.dir = dir_bits(dx, dy);
        p.ph = 0;
    }
    else
    {
        p.len /= 2;
        p.ph = 0;
        p.dir = 15;
    }
}
// the maximum over the wave (every lane gets it; all lanes must call it)
int wave_max_i(int v)
{
    v = max(v, wave_xor(v, 1));
    v = max(v, wave_xor(v, 2));
    v = max(v, wave_xor(v, 4));
    v = max(v, wave_xor(v, 8));
    v = max(v, wave_xor(v, 16));
    return v;
}
// a step's result: a move only to a strictly lower cost (as MAnalyse); an equal cost (a lower code only) is undone
bool ps_take(inout uint64_t best, inout uint bsad, uint64_t k0, uint s0)
{
    if ((best >> VC_BITS) < (k0 >> VC_BITS))
        return true;
    best = k0;
    bsad = s0;
    return false;
}

// trymany (MAnalyse trymany=true, G1Args fopt bit 1; the host sets it on the levels above level 0, with trymanyall on
// level 0 too): the level's search runs around every candidate on its own instead of around the best one only, and the
// lowest final key wins
bool many_on(G1Args a) { return (a.fopt & 2) != 0; }

// The steps of cand_search's walk. Each step evaluates up to GB positions; the walk is one loop with a single
// evaluation site, so the evaluation code (loads, SAD / SATD, chroma) is in the kernel once and not once per search type.
static const int CW_END = 0;   // end of a round (the round's key into the result)
static const int CW_ITER = 1;  // start of a round (trymany: one round per candidate)
static const int CW_CAND = 2;  // the candidates
static const int CW_TEMP = 3;  // the temporal candidate
static const int CW_SRCH = 4;  // start of the level's search around the round's best key
static const int CW_STEP = 5;  // types 0, 1, 2: one step (ps_off around the best)
static const int CW_PAT = 6;   // types 5, 6, 7 (UMH / lines): GB positions of the pattern around a fixed centre
static const int CW_HEX0 = 7;  // hexagon walk: the six points around the best
static const int CW_HEXW = 8;  // hexagon walk: the three new points after a move
static const int CW_SQ = 9;    // the 8 neighbours of the best (the end of a hexagon walk)
static const int CW_EXH = 10;  // exhaustive +-rad box around a fixed centre (without it), GB positions
static const int CW_DONE = 11;
static const int CW_BOX = 12;  // the coarsest level's +-rad box around zero (zero included), the wave's share of it

// a block's candidates cx / cy (n, at most GB; with tpo also the temporal candidate tx / ty, cost rules as tp_cand) and
// the level's search (cost rules bc; srch false: no search): without trymany the candidates are measured together and
// the search runs around the best of them; with trymany one search per candidate (the temporal one last). Keys order by
// cost, then by vector code, so the lowest key does not depend on the order of the searches. best / bsad: the result
// (start with ~0 / 0). The search types:
//   0, 1, 2: a sequence of steps of up to 8 positions around the best (ps_off; ps_take: a move only to a strictly lower
//     cost), until the step length is 0.
//   5 (UMH) and the line types: the pattern around the best at the start; type 5 then as type 4.
//   4 with rad > 1: the hexagon walk (the six points, then the three new points per move while it improves, at most
//     rad / 2 - 1 moves), then the 8 neighbours.
//   3, 4 with rad 1: the +-rad box around the best at the start.
// bw >= 0 (the coarsest level, wave bw of the group's 8): after the rounds also the wave's share of the +-rad box around
// zero (GB positions per wave in turn).
// Every lane of the wave takes the same path (the keys are wave sums).
void cand_search<let W16 : bool, let PEL : int, let CH : bool, let BK : int, let DCT : int, let C4 : bool>(REF_PARAMS, CREF_PARAMS, G1Args a, int rb, uint4 s, Lim L,
    BCtx bc, int cx[GB], int cy[GB], int n, bool tpo, int tx, int ty, bool srch, int bw, inout uint64_t best, inout uint bsad)
{
    uint all = 0;
    [ForceUnroll] for (int j = 0; j < GB; j++)
        if (j < n)
            all |= 1u << j;
    const bool many = many_on(a);
    const int iters = many ? n + (tpo ? 1 : 0) : 1;
    const int D = 2 * a.rad + 1, nbox = D * D, nc = nbox >> 1, npat = pat_np(a);
    int ph = CW_ITER, it = 0, base = 0, hi = 0, dir = 0, nst = 0;
    int ox = 0, oy = 0; // the centre of the step's positions
    uint64_t k = ~0ull, k0 = 0;
    uint ks = 0, s0 = 0, mc = 0;
    bool boxed = bw < 0;
    PS ps = ps_init(a);
    for (;;)
    {
        // the next step that evaluates positions (no loads here)
        for (;;)
        {
            if (ph == CW_END)
            {
                if (k < best)
                {
                    best = k;
                    bsad = ks;
                }
                it++;
                ph = CW_ITER;
            }
            if (ph == CW_ITER)
            {
                if (it >= iters)
                {
                    if (boxed)
                    {
                        ph = CW_DONE;
                        break;
                    }
                    boxed = true;
                    k = ~0ull;
                    ks = 0;
                    base = bw * GB;
                    ph = CW_BOX;
                }
            }
            if (ph == CW_BOX)
            {
                if (base < nbox)
                    break;
                ph = CW_END;
                continue;
            }
            if (ph == CW_ITER)
            {
                k = ~0ull;
                ks = 0;
                mc = many ? (it < n ? 1u << uint(it) : 0u) : all;
                ph = CW_CAND;
                if (mc != 0)
                    break;
                ph = CW_TEMP;
            }
            if (ph == CW_TEMP)
            {
                if (tpo && (!many || it == n))
                    break;
                ph = CW_SRCH;
            }
            if (ph == CW_SRCH)
            {
                if (!srch)
                {
                    ph = CW_END;
                    continue;
                }
                ox = cvx(key_code(k));
                oy = cvy(key_code(k));
                base = 0;
                if (a.st < 3)
                {
                    ps = ps_init(a);
                    nst = 0;
                    ph = CW_STEP;
                }
                else if (pat_type(a))
                    ph = CW_PAT;
                else
                    ph = hex_walk(a) ? CW_HEX0 : CW_EXH;
            }
            if (ph == CW_STEP)
            {
                if (ps.len > 0 && nst < PS_CAP)
                {
                    ox = cvx(key_code(k));
                    oy = cvy(key_code(k));
                    k0 = k;
                    s0 = ks;
                    break;
                }
                ph = CW_END;
                continue;
            }
            if (ph == CW_PAT)
            {
                if (base < npat)
                    break;
                if (a.st != 5)
                {
                    ph = CW_END;
                    continue;
                }
                ox = cvx(key_code(k));
                oy = cvy(key_code(k));
                base = 0;
                ph = hex_walk(a) ? CW_HEX0 : CW_EXH;
            }
            if (ph == CW_HEX0)
            {
                ox = cvx(key_code(k));
                oy = cvy(key_code(k));
                k0 = k;
                break;
            }
            if (ph == CW_HEXW)
            {
                if (hi < a.rad / 2)
                {
                    ox = cvx(key_code(k));
                    oy = cvy(key_code(k));
                    k0 = k;
                    break;
                }
                ph = CW_SQ;
            }
            if (ph == CW_SQ)
            {
                ox = cvx(key_code(k));
                oy = cvy(key_code(k));
                break;
            }
            // CW_EXH
            if (base < nbox - 1)
                break;
            ph = CW_END;
        }
        if (ph == CW_DONE)
            break;
        // the step's positions: a valid bit per position, the search's positions inside the limits only
        // (one branch per step kind around its own unrolled loop: a branch chain inside the loop cost a test chain per
        // position)
        int qx[GB], qy[GB];
        uint m = 0;
        if (ph == CW_CAND)
        {
            [ForceUnroll] for (int j = 0; j < GB; j++)
            {
                qx[j] = cx[j];
                qy[j] = cy[j];
            }
            m = mc;
        }
        else if (ph == CW_TEMP)
        {
            [ForceUnroll] for (int j = 0; j < GB; j++)
            {
                qx[j] = tx;
                qy[j] = ty;
            }
            m = 1;
        }
        else
        {
            uint v = 0;
            if (ph == CW_STEP)
            {
                [ForceUnroll] for (int j = 0; j < GB; j++)
                {
                    const int3 o = ps_off(ps, j);
                    qx[j] = ox + o.x;
                    qy[j] = oy + o.y;
                    if (o.z != 0)
                        v |= 1u << j;
                }
            }
            else if (ph == CW_HEX0)
            {
                [ForceUnroll] for (int j = 0; j < GB; j++)
                {
                    qx[j] = ox + hex_dx(j);
                    qy[j] = oy + hex_dy(j);
                }
                v = 0x3Fu;
            }
            else if (ph == CW_HEXW)
            {
                [ForceUnroll] for (int j = 0; j < GB; j++)
                {
                    const int d = (dir + 5 + j) % 6;
                    qx[j] = ox + hex_dx(d);
                    qy[j] = oy + hex_dy(d);
                }
                v = 0x7u;
            }
            else if (ph == CW_SQ)
            {
                [ForceUnroll] for (int j = 0; j < GB; j++)
                {
                    const int q = j + (j >= 4 ? 1 : 0); // 0..8 without the centre 4
                    qx[j] = ox + q - (q / 3) * 3 - 1;
                    qy[j] = oy + q / 3 - 1;
                }
                v = 0xFFu;
            }
            else if (ph == CW_PAT)
            {
                [ForceUnroll] for (int j = 0; j < GB; j++)
                {
                    const int2 o = pat_off(a, base + j);
                    qx[j] = ox + o.x;
                    qy[j] = oy + o.y;
                    if (base + j < npat)
                        v |= 1u << j;
                }
            }
            else if (ph == CW_BOX)
            {
                [ForceUnroll] for (int j = 0; j < GB; j++)
                {
                    const int q = base + j;
                    qx[j] = q - (q / D) * D - a.rad;
                    qy[j] = q / D - a.rad;
                    if (q < nbox)
                        v |= 1u << j;
                }
            }
            else
            {
                [ForceUnroll] for (int j = 0; j < GB; j++)
                {
                    const int q0 = base + j, q = q0 + (q0 >= nc ? 1 : 0);
                    qx[j] = ox + q - (q / D) * D - a.rad;
                    qy[j] = oy + q / D - a.rad;
                    if (q0 < nbox - 1)
                        v |= 1u << j;
                }
            }
            [ForceUnroll] for (int j = 0; j < GB; j++)
                if (((v >> j) & 1u) != 0 && L.ok(qx[j], qy[j]))
                    m |= 1u << j;
        }
        // the temporal candidate's cost rules: bc with that vector as the only spatial predictor (as tp_cand's); made
        // here and not kept in registers across the walk
        BCtx bx = bc;
        if (ph == CW_TEMP)
        {
            bx.n = 1;
            bx.c[0] = vcode(tx, ty);
        }
        eval_group8<W16, PEL, CH, BK, DCT, C4>(REF_ARGS, CREF_ARGS, a, rb, s, qx, qy, m, bx, k, ks);
        // the step's result
        if (ph == CW_CAND)
            ph = CW_TEMP;
        else if (ph == CW_TEMP)
            ph = CW_SRCH;
        else if (ph == CW_STEP)
        {
            const bool imp = ps_take(k, ks, k0, s0);
            ps_next(ps, imp, cvx(key_code(k)) - ox, cvy(key_code(k)) - oy);
            nst++;
        }
        else if (ph == CW_PAT || ph == CW_EXH)
            base += GB;
        else if (ph == CW_BOX)
            base += 8 * GB;
        else if (ph == CW_HEX0 || ph == CW_HEXW)
        {
            if (k == k0)
                ph = CW_SQ;
            else
            {
                dir = hex_dir(cvx(key_code(k)) - ox, cvy(key_code(k)) - oy);
                hi = ph == CW_HEX0 ? 1 : hi + 1;
                ph = CW_HEXW;
            }
        }
        else
            ph = CW_END;
    }
}

void put_vec(G1Args a, RWStructuredBuffer<int> pay, int b, int code, uint sad)
{
    const int o = a.o_pay + 1 + 3 * b;
    pay[o] = cvx(code);
    pay[o + 1] = cvy(code);
    pay[o + 2] = int(sad);
    // level 0 with the rescue on: a block that k_g1_bsel would test (bad_cand) sets the list count word (cleared by
    // k_g1_clear), so k_g1_bsel can skip its scan when no block is a candidate
    if (a.words > 0 && a.brange != 0 && b > 1 && (a.bsad < 0 || int(sad) > a.bsad))
        InterlockedOr(pay[a.o_list], 1);
}

// ---- clearing ------------------------------------------------------------------------------------------------------

// clears the histograms and global keys of the search (the first dispatch of a search)
[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_clear(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1ClrArgs p,
    uniform RWStructuredBuffer<int> pay)
{
    const int i = int(gid.x) * 256 + int(gtid.x);
    if (i < p.nzero)
        pay[p.o_zero + i] = 0;
}

// ---- coarsest level: one group per block, the +-RT box spread over the 8 waves ---------------------------------------

groupshared uint64_t t_key[8];
groupshared uint t_sad[8];

// s4 / s1, r4 / r1: the level's source / reference plane as 16-byte and as 4-byte words (W16: 16-bit samples)
[ForceInline] // the pair kernels call it twice: inlined, no call stack
void top_body<let W16 : bool>(uint3 gid, uint3 gtid, G1Args a, StructuredBuffer<uint4> s4, StructuredBuffer<uint> s1,
    StructuredBuffer<uint4> r4, StructuredBuffer<uint> r1, RWStructuredBuffer<int> pay)
{
    top_body_c<W16, false, 0, 0, false>(gid, gtid, a, s4, s1, r4, r1, s1, r1, pay);
}

// CH: with chroma (cs / cr: the source / reference super frame's buffer)
[ForceInline]
void top_body_c<let W16 : bool, let CH : bool, let BK : int, let DCT : int, let C4 : bool>(uint3 gid, uint3 gtid, G1Args a, StructuredBuffer<uint4> s4,
    StructuredBuffer<uint> s1, StructuredBuffer<uint4> r4, StructuredBuffer<uint> r1, StructuredBuffer<uint> cs,
    StructuredBuffer<uint> cr, RWStructuredBuffer<int> pay)
{
    const int tid = int(gtid.x), warp = tid >> 5, lane = tid & 31, b = int(gid.x);
    const int bx = b % a.nbx, by = b / a.nbx, x0 = bx * a.stp, y0 = by * a.stpV;
    const Lim L = lim_of(a, x0, y0);
    const int rb = lane_rb<BK>(a, x0, y0, lane);
    const uint4 s = load8<W16>(s4, s1, rb, a.ns);
    const CLane cl = clane_bk<W16, CH, BK, C4>(cs, a, x0, y0, lane);
    const Q3 qq = q3_of<W16, CH, BK, C4>(s4, s1, cs, a, rb, x0, y0, lane);
    const BCtx bc = top_ctx(a, by);
    uint64_t best = ~0ull;
    uint bsad = 0;
    // top_wave: the pattern / walk from zero (the best candidate of a coarsest-level block), wave 0 alone; else the +-rad
    // box around zero, zero included, spread over the 8 waves. temporal=true: the previous frame's vector (wave 0; in the
    // box case trymany adds the search around it); trymany: the search around each candidate.
    const bool tw = top_wave(a);
    int tx = 0, ty = 0;
    BCtx bt = bc;
    bool tpo = false;
    if (warp == 0)
        tpo = tp_cand(a, pay, b, L, bc, tx, ty, bt);
    if (!tw || warp == 0) // the same in every lane of a wave
    {
        int qx[GB], qy[GB];
        [ForceUnroll] for (int j = 0; j < GB; j++)
        {
            qx[j] = 0;
            qy[j] = 0;
        }
        cand_search<W16, 1, CH, BK, DCT, C4>(REF_ONE, CREF_ARGS, a, rb, s, L, bc, qx, qy, tw ? 1 : 0, tpo, tx, ty,
            tw || many_on(a), tw ? -1 : warp, best, bsad);
    }
    if (lane == 0)
    {
        t_key[warp] = best;
        t_sad[warp] = bsad;
    }
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0)
    {
        for (int i = 1; i < 8; i++)
            if (t_key[i] < best)
            {
                best = t_key[i];
                bsad = t_sad[i];
            }
        const int c = key_code(best);
        put_vec(a, pay, b, c, bsad);
        if (b == 0)
        {
            pay[a.o_pay] = a.nbx * a.nby * 3 + 1;
            if (a.words > 0)
            {
                pay[0] = a.words;
                pay[1] = 1;
            }
        }
        if (a.o_bins >= 0)
            hist_add(a, pay, c, 1);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform RWStructuredBuffer<int> pay)
{
    top_body<false>(gid, gtid, a, s4, s1, r4, r1, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform RWStructuredBuffer<int> pay)
{
    top_body<true>(gid, gtid, a, s4, s1, r4, r1, pay);
}

// ---- small levels: one wave per block, 8 blocks per group ------------------------------------------------------------

groupshared int p_code[8];

[ForceInline] // the pair kernels call it twice: inlined, no call stack
void plain_body<let W16 : bool, let PEL : int>(uint3 gid, uint3 gtid, G1Args a, StructuredBuffer<uint4> s4,
    StructuredBuffer<uint> s1, REF_PARAMS, RWStructuredBuffer<int> pay)
{
    plain_body_c<W16, PEL, false, 0, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, s1, r1, pay);
}

// CH: with chroma (cs / cr: the source / reference super frame's buffer)
[ForceInline]
void plain_body_c<let W16 : bool, let PEL : int, let CH : bool, let BK : int, let DCT : int, let C4 : bool>(uint3 gid, uint3 gtid, G1Args a_in,
    StructuredBuffer<uint4> s4, StructuredBuffer<uint> s1, REF_PARAMS, StructuredBuffer<uint> cs, StructuredBuffer<uint> cr,
    RWStructuredBuffer<int> pay)
{
    const G1Args a = dw_of<DCT>(fsh_z(a_in, gid), pay);
    const int tid = int(gtid.x), warp = tid >> 5, lane = tid & 31;
    const int b = int(gid.x) * 8 + warp, nblk = a.nbx * a.nby;
    int code = -1;
    if (b < nblk) // the same in every lane of a wave
    {
        const int bx = b % a.nbx, by = b / a.nbx, x0 = bx * a.stp, y0 = by * a.stpV;
        const Lim L = lim_of(a, x0, y0);
        int gx, gy;
        global_of(a, pay, gx, gy);
        int cx[8], cy[8];
        BCtx bc;
        const int n = make_cands(a, pay, L, gx, gy, bx, by, cx, cy, bc);
        // 16-wide blocks of at most 8 rows (16x8, 16x4, 16x2) fill lanes 0 .. 15 of the 16x16 layout: lanes 16 .. 31 take
        // the same samples and the evaluations run two positions at a time (eval_d2)
        const bool d2 = BK == 0 && a.bsz == 16 && a.bszV <= 8;
        const int ln = d2 ? (lane & 15) : lane;
        const int rb = lane_rb<BK>(a, x0, y0, ln);
        const uint4 s = load8<W16>(s4, s1, rb, a.ns);
        const CLane cl = clane_bk<W16, CH, BK, C4>(cs, a, x0, y0, ln);
        Q3 qq = q3_of<W16, CH, BK, C4>(s4, s1, cs, a, rb, x0, y0, ln);
        qq.d2 = d2;
        uint64_t best = ~0ull;
        uint bsad = 0;
        // the candidates (at most 8) in one batch, temporal=true: the previous frame's vector; then the search around
        // the best (trymany: around each)
        int tx, ty;
        BCtx bt;
        const bool tpo = tp_cand(a, pay, b, L, bc, tx, ty, bt);
        cand_search<W16, PEL, CH, BK, DCT, C4>(REF_ARGS, CREF_ARGS, a, rb, s, L, bc, cx, cy, n, tpo, tx, ty, true, -1, best, bsad);
        code = key_code(best);
        if (lane == 0)
            put_vec(a, pay, b, code, bsad);
    }
    if (gid.x == 0 && tid == 0)
    {
        pay[a.o_pay] = nblk * 3 + 1;
        if (a.words > 0)
        {
            pay[0] = a.words;
            pay[1] = 1;
        }
    }
    if (a.o_bins >= 0)
    {
        if (lane == 0)
            p_code[warp] = code;
        GroupMemoryBarrierWithGroupSync();
        if (tid < 8)
        {
            // one vote per distinct vector of the group
            const int c = p_code[tid];
            int n = 0;
            bool first = true;
            for (int j = 0; j < 8; j++)
                if (p_code[j] == c)
                {
                    n++;
                    if (j < tid)
                        first = false;
                }
            if (c >= 0 && first)
                hist_add(a, pay, c, n);
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform RWStructuredBuffer<int> pay)
{
    plain_body<false, 1>(gid, gtid, a, s4, s1, REF_ONE, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform RWStructuredBuffer<int> pay)
{
    plain_body<true, 1>(gid, gtid, a, s4, s1, REF_ONE, pay);
}

// ---- small coarse levels: one group per block, the positions of each step spread over the 8 waves ---------------------
// The same positions, steps and cost keys as k_g1_plain (cand_search), so the same vectors; the positions of a step run
// one per wave at the same time instead of one after another in one wave (the level's latency is the chain of steps,
// not the work). For levels with few blocks (the host picks it below a block count).

// one position of a wave (on: the same in every lane of the wave)
void eval1<let W16 : bool, let CH : bool, let BK : int, let DCT : int, let C4 : bool>(StructuredBuffer<uint4> r4, StructuredBuffer<uint> r1, CREF_PARAMS, G1Args a,
    int rb, uint4 s, int qx, int qy, bool on, BCtx bc, inout uint64_t best, inout uint bsad)
{
    if (!on)
        return;
    if (BK == 1)
    {
        int bx[1], by[1];
        bx[0] = qx;
        by[0] = qy;
        eval_b32<W16, 1, CH, 1, DCT, C4>(r4, r1, r4, r1, r4, r1, r4, r1, CREF_ARGS, a, rb, s, bx, by, 1u, bc, best, bsad);
        return;
    }
    if (BK == 2)
    {
        int bx[1], by[1];
        bx[0] = qx;
        by[0] = qy;
        eval_b8<W16, 1, CH, 1, DCT, C4>(r4, r1, r4, r1, r4, r1, r4, r1, CREF_ARGS, a, rb, s, bx, by, 1u, bc, best, bsad);
        return;
    }
    if (BK == 3)
    {
        int bx[1], by[1];
        bx[0] = qx;
        by[0] = qy;
        eval_w<W16, 1, CH, 1, DCT>(r4, r1, r4, r1, r4, r1, r4, r1, CREF_ARGS, a, rb, bx, by, 1u, bc, best, bsad);
        return;
    }
    const uint4 r = load8<W16>(r4, r1, rb + qy * a.pitch + qx, a.ns);
    uint4 rc = uint4(0, 0, 0, 0), rt = rc;
    if (CH)
        rc = cref_lane<W16, 1>(cr, a, cl, qx, qy);
    if (CH && C4)
        rt = cref_lane_t<W16, 1>(cr, a, cl, qx, qy);
    uint sad = luma_wave<DCT, 2>(a, s, r, qq.m0);
    if (CH)
        sad += cscale(a, uint(wave_sum(int(csad_lane<C4>(cl, rc, rt)))));
    const uint64_t k = cost_key(a, bc, sad, qx, qy);
    if (k < best)
    {
        best = k;
        bsad = sad;
    }
}

// the best of the group's NW waves, in every wave (t_key / t_sad of the coarsest level's kernel)
void grp_min<let NW : int>(int warp, int lane, inout uint64_t best, inout uint bsad)
{
    if (lane == 0)
    {
        t_key[warp] = best;
        t_sad[warp] = bsad;
    }
    GroupMemoryBarrierWithGroupSync();
    [ForceUnroll] for (int i = 0; i < NW; i++)
        if (t_key[i] < best)
        {
            best = t_key[i];
            bsad = t_sad[i];
        }
    GroupMemoryBarrierWithGroupSync(); // every wave has read t_key before the next step writes it
}

// NW: waves of the group (8, or 4 for levels with more blocks: more groups in flight); a step's positions are spread
// over the waves (position k + wave, k += NW), the same positions in every form
[ForceInline] // the pair kernels call it twice: inlined, no call stack
void pgrp_body<let W16 : bool, let NW : int>(uint3 gid, uint3 gtid, G1Args a, StructuredBuffer<uint4> s4, StructuredBuffer<uint> s1,
    StructuredBuffer<uint4> r4, StructuredBuffer<uint> r1, RWStructuredBuffer<int> pay)
{
    pgrp_body_c<W16, NW, false, 0, 0, false>(gid, gtid, a, s4, s1, r4, r1, s1, r1, pay);
}

// CH: with chroma (cs / cr: the source / reference super frame's buffer)
[ForceInline]
void pgrp_body_c<let W16 : bool, let NW : int, let CH : bool, let BK : int, let DCT : int, let C4 : bool>(uint3 gid, uint3 gtid, G1Args a_in, StructuredBuffer<uint4> s4,
    StructuredBuffer<uint> s1, StructuredBuffer<uint4> r4, StructuredBuffer<uint> r1, StructuredBuffer<uint> cs,
    StructuredBuffer<uint> cr, RWStructuredBuffer<int> pay)
{
    const G1Args a = dw_of<DCT>(a_in, pay);
    const int tid = int(gtid.x), warp = tid >> 5, lane = tid & 31, b = int(gid.x), nblk = a.nbx * a.nby;
    const int bx = b % a.nbx, by = b / a.nbx, x0 = bx * a.stp, y0 = by * a.stpV;
    const Lim L = lim_of(a, x0, y0);
    int gx, gy;
    global_of(a, pay, gx, gy);
    int cx[8], cy[8];
    BCtx bc;
    const int n = make_cands(a, pay, L, gx, gy, bx, by, cx, cy, bc);
    const int rb = lane_rb<BK>(a, x0, y0, lane);
    const uint4 s = load8<W16>(s4, s1, rb, a.ns);
    const CLane cl = clane_bk<W16, CH, BK, C4>(cs, a, x0, y0, lane);
    const Q3 qq = q3_of<W16, CH, BK, C4>(s4, s1, cs, a, rb, x0, y0, lane);
    uint64_t best = ~0ull;
    uint bsad = 0;
    {
        // the candidates (at most 8): wave w the (k + w)-th (selects, no dynamic index into the arrays)
        [ForceUnroll] for (int k = 0; k < 8; k += NW)
        {
            int qx = 0, qy = 0;
            [ForceUnroll] for (int j = 0; j < 8; j++)
                if (j == k + warp)
                {
                    qx = cx[j];
                    qy = cy[j];
                }
            eval1<W16, CH, BK, DCT, C4>(r4, r1, CREF_ARGS, a, rb, s, qx, qy, k + warp < n, bc, best, bsad);
        }
        {
            // temporal=true: the previous frame's vector (the last wave)
            int tx, ty;
            BCtx bt;
            const bool tp = tp_cand(a, pay, b, L, bc, tx, ty, bt);
            eval1<W16, CH, BK, DCT, C4>(r4, r1, CREF_ARGS, a, rb, s, tx, ty, tp && warp == NW - 1, bt, best, bsad);
        }
        grp_min<NW>(warp, lane, best, bsad);
    }
    if (pat_type(a))
    {
        // UMH / line: the pattern around the best candidate (a fixed centre), the positions spread over the waves
        const int ux = cvx(key_code(best)), uy = cvy(key_code(best)), np = pat_np(a);
        for (int base = 0; base < np; base += NW) // the same trip count in every thread
        {
            const int q = base + warp;
            const int2 o = pat_off(a, q);
            const int qx = ux + o.x, qy = uy + o.y;
            eval1<W16, CH, BK, DCT, C4>(r4, r1, CREF_ARGS, a, rb, s, qx, qy, q < np && L.ok(qx, qy), bc, best, bsad);
        }
        grp_min<NW>(warp, lane, best, bsad);
    }
    if (a.st < 3)
    {
        // the step searches: a step's positions (at most 8) spread over the waves
        PS ps = ps_init(a);
        for (int n = 0; ps.len > 0 && n < PS_CAP; n++) // the same in every thread (best is the group's after grp_min)
        {
            const int cx0 = cvx(key_code(best)), cy0 = cvy(key_code(best));
            const uint64_t k0 = best;
            const uint s0 = bsad;
            [ForceUnroll] for (int k = 0; k < 8; k += NW)
            {
                const int3 o = ps_off(ps, k + warp);
                const int qx = cx0 + o.x, qy = cy0 + o.y;
                eval1<W16, CH, BK, DCT, C4>(r4, r1, CREF_ARGS, a, rb, s, qx, qy, o.z != 0 && L.ok(qx, qy), bc, best, bsad);
            }
            grp_min<NW>(warp, lane, best, bsad);
            const bool imp = ps_take(best, bsad, k0, s0);
            ps_next(ps, imp, cvx(key_code(best)) - cx0, cvy(key_code(best)) - cy0);
        }
    }
    else if (hex_walk(a))
    {
        // the hexagon walk as cand_search: the 6 points, the moves (3 new points each), then the square refine
        int cx0 = cvx(key_code(best)), cy0 = cvy(key_code(best));
        const uint64_t k0 = best;
        {
            [ForceUnroll] for (int k = 0; k < 6; k += NW)
            {
                const int qx = cx0 + hex_dx(k + warp), qy = cy0 + hex_dy(k + warp);
                eval1<W16, CH, BK, DCT, C4>(r4, r1, CREF_ARGS, a, rb, s, qx, qy, k + warp < 6 && L.ok(qx, qy), bc, best, bsad);
            }
            grp_min<NW>(warp, lane, best, bsad);
        }
        if (best != k0) // the same in every thread
        {
            int dir = hex_dir(cvx(key_code(best)) - cx0, cvy(key_code(best)) - cy0);
            for (int i = 1; i < a.rad / 2; i++)
            {
                cx0 = cvx(key_code(best));
                cy0 = cvy(key_code(best));
                const uint64_t k1 = best;
                [ForceUnroll] for (int k = 0; k < 3; k += NW)
                {
                    const int d = (dir + 5 + k + warp) % 6;
                    const int qx = cx0 + hex_dx(d), qy = cy0 + hex_dy(d);
                    eval1<W16, CH, BK, DCT, C4>(r4, r1, CREF_ARGS, a, rb, s, qx, qy, k + warp < 3 && L.ok(qx, qy), bc, best, bsad);
                }
                grp_min<NW>(warp, lane, best, bsad);
                if (best == k1)
                    break;
                dir = hex_dir(cvx(key_code(best)) - cx0, cvy(key_code(best)) - cy0);
            }
        }
        {
            const int wx = cvx(key_code(best)), wy = cvy(key_code(best));
            [ForceUnroll] for (int k = 0; k < 8; k += NW)
            {
                const int q = k + warp + (k + warp >= 4 ? 1 : 0); // 0..8 without the centre 4
                const int qx = wx + q - (q / 3) * 3 - 1, qy = wy + q / 3 - 1;
                eval1<W16, CH, BK, DCT, C4>(r4, r1, CREF_ARGS, a, rb, s, qx, qy, L.ok(qx, qy), bc, best, bsad);
            }
            grp_min<NW>(warp, lane, best, bsad);
        }
    }
    else if (a.st <= 5)
    {
        // exhaustive +-rad around the best candidate (a fixed centre): the np - 1 positions without the centre
        const int wx = cvx(key_code(best)), wy = cvy(key_code(best));
        const int D = 2 * a.rad + 1, np = D * D, nc = np >> 1;
        for (int base = 0; base < np - 1; base += NW) // the same trip count in every thread
        {
            const int q0 = base + warp, q = q0 + (q0 >= nc ? 1 : 0);
            const int qx = wx + q - (q / D) * D - a.rad, qy = wy + q / D - a.rad;
            eval1<W16, CH, BK, DCT, C4>(r4, r1, CREF_ARGS, a, rb, s, qx, qy, q0 < np - 1 && L.ok(qx, qy), bc, best, bsad);
        }
        grp_min<NW>(warp, lane, best, bsad);
    }
    if (tid == 0)
    {
        const int c = key_code(best);
        put_vec(a, pay, b, c, bsad);
        if (b == 0)
        {
            pay[a.o_pay] = nblk * 3 + 1;
            if (a.words > 0)
            {
                pay[0] = a.words;
                pay[1] = 1;
            }
        }
        if (a.o_bins >= 0)
            hist_add(a, pay, c, 1);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform RWStructuredBuffer<int> pay)
{
    pgrp_body<false, 8>(gid, gtid, a, s4, s1, r4, r1, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform RWStructuredBuffer<int> pay)
{
    pgrp_body<false, 4>(gid, gtid, a, s4, s1, r4, r1, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform RWStructuredBuffer<int> pay)
{
    pgrp_body<true, 8>(gid, gtid, a, s4, s1, r4, r1, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform RWStructuredBuffer<int> pay)
{
    pgrp_body<true, 4>(gid, gtid, a, s4, s1, r4, r1, pay);
}

// level 0 of a pel 2 super: one wave per block as k_g1_plain, vectors in half samples, the reference read from its four
// sub-sample planes
[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform RWStructuredBuffer<int> pay)
{
    plain_body<false, 2>(gid, gtid, a, s4, s1, REF_ARGS, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform RWStructuredBuffer<int> pay)
{
    plain_body<true, 2>(gid, gtid, a, s4, s1, REF_ARGS, pay);
}

// ---- large levels and level 0: tiles of 8x8 blocks, shared 8x8 cells, +-1 box per block -----------------------------

groupshared uint c_src[72 * 36];   // the tile's source samples (72 x 72; 16-bit: 2 per word, 36 per row; 8-bit: 4 per
                                   // word, 18 per row)
groupshared uint c_src8[72 * 18];  // 8-bit samples where the SADs widen them (src8): bytes, 18 words per row
// c_u: arrays whose lifetimes do not overlap share one region (less shared memory: the Vulkan compiler of one vendor
// gives a group more registers the more shared memory it has, and fewer groups fit on a multiprocessor).
// Phase A (candidates .. ranking): the hash slots [0, HS) (free: ~0u; else a vector code; the count of blocks that added
// it in c_hc: a tile adds each code at most once per block, at most 64 times), the occupied slots [CU_HL, CU_HL + HS),
// the candidate slots of the tile's blocks [CU_CAND, CU_CAND + 512) (vector codes, ~0u: none).
// Phase B (after the barrier behind the ranking): the SAD of every 8x8 cell (9 x 9) per union vector [0, UP * 81), the
// blocks' final codes [CU_FC, CU_FC + 64) (written while other threads still read cell SADs: a separate range)
static const int CU_HL = HS;
static const int CU_CAND = 2 * HS;
static const int CU_FC = UP * 81;
static const int CU_N = 2 * HS + 64 * 8;
groupshared uint c_u[CU_N];
groupshared int c_nocc;
groupshared uint c_hc[HS / 4];    // the block count of each hash slot: one byte per slot (at most 64)
groupshared int c_uvec[UP];
groupshared int c_bp[64];         // cost rules of the tile's blocks (BCtx): predictor (pk16), faded lambda, global vector
groupshared int c_blam[64];       // (pk16), spatial predictors (5 codes per block); n is always 5
groupshared int c_bg[64];
groupshared int c_bsp[64 * 5];
groupshared uint c_cu[UP * 81];   // chroma (CH): U + V SADs of the chroma cells of the union vectors (not scaled)

// a vector of c_bp / c_bg: 16 bits per component
int pk16(int vx, int vy) { return (vy << 16) | (vx & 0xFFFF); }
int pkx(int p) { return (p << 16) >> 16; }
int pky(int p) { return p >> 16; }

// 8-bit samples whose SADs are taken on 16-bit lanes: the tile keeps them as bytes (c_src8, half the shared memory of the
// widened form: more groups fit on a multiprocessor) and widens each word where it is read
bool src8<let W16 : bool>() { return !W16 && !bytes_sad(); }

// widened source word i (2 samples, 16-bit lanes) of tile row r from the row base sw (c_src: 36 words per row; src8:
// c_src8, 18 words per row, sw in that layout)
uint csw<let W16 : bool>(int sw, int r, int i)
{
    if (src8<W16>())
        return wid(c_src8[sw + r * 18 + (i >> 1)] >> uint((i & 1) * 16));
    return c_src[sw + r * 36 + i];
}

// the best of the 4 threads of a block (lanes 4k .. 4k + 3; every lane of the wave calls it)
void min4(inout uint64_t best, inout uint bs)
{
    [ForceUnroll] for (int m = 1; m <= 2; m <<= 1)
    {
        const uint64_t ok = wave_xor64(best, m);
        const uint os = wave_xor(bs, m);
        if (ok < best)
        {
            best = ok;
            bs = os;
        }
    }
}

void hinsert(int code)
{
    uint h = (uint(code) * 2654435761u) >> 23; // HS = 512 slots
    for (int t = 0; t < HS; t++)               // linear probing; the table never fills (at most 448 entries)
    {
        uint prev;
        InterlockedCompareExchange(c_u[h], ~0u, uint(code), prev);
        if (prev == ~0u)
        {
            int i;
            InterlockedAdd(c_nocc, 1, i);
            c_u[CU_HL + i] = h;
            InterlockedAdd(c_hc[h >> 2], 1u << ((h & 3u) * 8u));
            return;
        }
        if (prev == uint(code))
        {
            InterlockedAdd(c_hc[h >> 2], 1u << ((h & 3u) * 8u));
            return;
        }
        h = (h + 1u) & uint(HS - 1);
    }
}

int hcount(uint h) { return int((c_hc[h >> 2] >> ((h & 3u) * 8u)) & 255u); }

// rank of a union candidate: more blocks first, then shorter, then the code (unique). Two 32-bit words compared in order
// (rk: blocks and length; the code), not one 64-bit key
uint rkey(int cnt, int code)
{
    return (uint(1023 - cnt) << 17) | uint(abs(cvx(code)) + abs(cvy(code)));
}
bool rless(uint ka, int ca, uint kb, int cb) { return ka < kb || (ka == kb && ca < cb); }

// five aligned words of the 20 bytes of an 8-bit plane from sample index st (st may be one or two samples before the
// plane: the word indices are clamped, such samples are unused)
void row20b(StructuredBuffer<uint> r1, int st, int ns, out uint A[5])
{
    const int w0 = st >> 2, wl = (ns - 1) >> 2;
    const uint sh = uint(st & 3) * 8u;
    uint x[6];
    [ForceUnroll] for (int i = 0; i < 6; i++)
        x[i] = r1[clampi(w0 + i, 0, wl)];
    [ForceUnroll] for (int i = 0; i < 5; i++)
        A[i] = funnel_r(x[i], x[i + 1], sh);
}

// refine9 for 8-bit samples as bytes (c_src 18 words per row, a block row = 4 words)
void refine9b(StructuredBuffer<uint> r1, int rb, int pitch, int ns, int sw, inout uint acc[9])
{
    [ForceUnroll] for (int i = 0; i < 9; i++)
        acc[i] = 0;
    [ForceUnroll] for (int j = 0; j < 6; j++)
    {
        uint A[5];
        row20b(r1, rb + j * pitch, ns, A);
        uint o[3][4];
        [ForceUnroll] for (int k = 0; k < 4; k++)
        {
            o[0][k] = A[k];
            o[1][k] = funnel_r(A[k], A[k + 1], 8u);
            o[2][k] = funnel_r(A[k], A[k + 1], 16u);
        }
        [ForceUnroll] for (int r = 0; r < 4; r++)
        {
            const int dy = j - 1 - r;
            if (dy >= -1 && dy <= 1)
            {
                uint sv[4];
                [ForceUnroll] for (int k = 0; k < 4; k++)
                    sv[k] = c_src[sw + r * 18 + k];
                [ForceUnroll] for (int d = 0; d < 3; d++)
                {
                    const int q = (dy + 1) * 3 + d;
                    uint t = acc[q];
                    [ForceUnroll] for (int k = 0; k < 4; k++)
                        t = sadb(t, sv[k], o[d][k]);
                    acc[q] = t;
                }
            }
        }
    }
    [ForceUnroll] for (int i = 0; i < 9; i++)
    {
        uint v = acc[i];
        v += wave_xor(v, 1);
        v += wave_xor(v, 2);
        acc[i] = v;
    }
}

// refine25 for 8-bit samples as bytes
void refine25b(StructuredBuffer<uint> r1, int rb, int pitch, int ns, int sw, inout uint acc[25])
{
    [ForceUnroll] for (int i = 0; i < 25; i++)
        acc[i] = 0;
    [ForceUnroll] for (int j = 0; j < 8; j++)
    {
        uint A[5];
        row20b(r1, rb + j * pitch, ns, A);
        uint o[5][4];
        [ForceUnroll] for (int k = 0; k < 4; k++)
        {
            o[0][k] = A[k];
            [ForceUnroll] for (int d = 1; d < 4; d++)
                o[d][k] = funnel_r(A[k], A[k + 1], uint(8 * d));
            o[4][k] = A[k + 1];
        }
        [ForceUnroll] for (int r = 0; r < 4; r++)
        {
            const int dy = j - 2 - r;
            if (dy >= -2 && dy <= 2)
            {
                uint sv[4];
                [ForceUnroll] for (int k = 0; k < 4; k++)
                    sv[k] = c_src[sw + r * 18 + k];
                [ForceUnroll] for (int d = 0; d < 5; d++)
                {
                    const int q = (dy + 2) * 5 + d;
                    uint t = acc[q];
                    [ForceUnroll] for (int k = 0; k < 4; k++)
                        t = sadb(t, sv[k], o[d][k]);
                    acc[q] = t;
                }
            }
        }
    }
    [ForceUnroll] for (int i = 0; i < 25; i++)
    {
        uint v = acc[i];
        v += wave_xor(v, 1);
        v += wave_xor(v, 2);
        acc[i] = v;
    }
}

// two bytes of v (bits 0-15) as the halves 1024 + b (exact), lanes x / y
uint hw2(uint v) { return ((v & 0xFFu) | ((v & 0xFF00u) << 8)) | 0x64006400u; }

// refine_s for 8-bit samples on packed half-precision lanes (one instruction subtracts / adds two lanes where the GPU
// has packed half arithmetic): (1024 + s) - (1024 + r) = s - r exactly, |s - r| from the abs of the difference, and a
// lane sums at most 8 differences of a row (8 x 255 = 2040 < 2048: every sum is an exact integer). Same sums as
// refine_s; measured on one Vulkan driver: the box phase about 1.5x faster than refine_s.
void refine_h<let R : int, let NP : int>(StructuredBuffer<uint> r1, int rb, int pitch, int ns, int sw, inout uint acc[NP])
{
    const int D = 2 * R + 1;
    [ForceUnroll] for (int i = 0; i < NP; i++)
        acc[i] = 0;
    [ForceUnroll] for (int j = 0; j < 4 + 2 * R; j++)
    {
        const int st = rb + j * pitch;
        const int w0 = st >> 2, wl = (ns - 1) >> 2;
        const uint sh = uint(st & 3) * 8u;
        uint x[6];
        [ForceUnroll] for (int i = 0; i < 6; i++)
            x[i] = r1[clampi(w0 + i, 0, wl)];
        uint e[10], o[9]; // e[i]: samples 2i, 2i + 1; o[i]: samples 2i + 1, 2i + 2
        [ForceUnroll] for (int k = 0; k < 5; k++)
        {
            const uint v = funnel_r(x[k], x[k + 1], sh);
            e[2 * k] = hw2(v);
            e[2 * k + 1] = hw2(v >> 16);
        }
        [ForceUnroll] for (int i = 0; i < 9; i++)
            o[i] = funnel_r(e[i], e[i + 1], 16u);
        [ForceUnroll] for (int r = 0; r < 4; r++)
        {
            const int dy = j - R - r;
            if (dy >= -R && dy <= R)
            {
                half2 s[8];
                [ForceUnroll] for (int i = 0; i < 4; i++)
                {
                    const uint w = c_src8[sw + r * 18 + i];
                    s[2 * i] = bit_cast<half2>(hw2(w));
                    s[2 * i + 1] = bit_cast<half2>(hw2(w >> 16));
                }
                [ForceUnroll] for (int d = 0; d < D; d++)
                {
                    half2 h = half2(half(0.0), half(0.0));
                    [ForceUnroll] for (int i = 0; i < 8; i++)
                        h += abs(s[i] - bit_cast<half2>((d & 1) != 0 ? o[i + (d >> 1)] : e[i + (d >> 1)]));
                    acc[(dy + R) * D + d] += uint(float(h.x)) + uint(float(h.y));
                }
            }
        }
    }
    [ForceUnroll] for (int i = 0; i < NP; i++)
    {
        uint v = acc[i];
        v += wave_xor(v, 1);
        v += wave_xor(v, 2);
        acc[i] = v;
    }
}
// +-1 box of one block around (wx, wy) (4 threads per block, 4 rows each): 6 reference rows of 20 samples, all 9
// positions accumulated, partial SADs summed over the 4 threads. acc[(dy + 1) * 3 + dx + 1]. Every thread of the group
// runs it (wave shuffles with all lanes). rb: sample index of the reference at (x0 + wx - 1, row - 1 + wy) of the
// thread's first row; sw: c_src word index of the thread's first source row. r1: the reference plane (ns samples) as
// 4-byte words, every word index clamped to the plane (a row may start one sample before it; such samples are unused).
// refine9 / refine25 where no packed SAD instruction exists (bytes_sad() false): the samples are split out of their
// words once per reference row (and per source row) and compared one by one; 8-bit samples are taken as bytes (no
// widening). Same sums as the word form; measured on one Vulkan driver: fewer registers, the box phase 1-8 % faster.
// R: box radius, NP = (2 R + 1)^2; acc, rb and sw as refine9 / refine25.
void refine_s<let W16 : bool, let R : int, let NP : int>(StructuredBuffer<uint> r1, int rb, int pitch, int ns, int sw,
    inout uint acc[NP])
{
    if (!W16)
    {
        refine_h<R, NP>(r1, rb, pitch, ns, sw, acc);
        return;
    }
    const int D = 2 * R + 1, NS = 16 + 2 * R; // positions per row, reference samples per row
    [ForceUnroll] for (int i = 0; i < NP; i++)
        acc[i] = 0;
    [ForceUnroll] for (int j = 0; j < 4 + 2 * R; j++)
    {
        const int st = rb + j * pitch;
        int p[20];
        if (W16)
        {
            const int rw = st >> 1, wl = (ns - 1) >> 1;
            const uint sh = uint(st & 1) * 16u;
            uint sv[11];
            [ForceUnroll] for (int i = 0; i < NS / 2 + 1; i++)
                sv[i] = r1[clampi(rw + i, 0, wl)];
            [ForceUnroll] for (int i = 0; i < NS / 2; i++)
            {
                const uint o = funnel_r(sv[i], sv[i + 1], sh);
                p[2 * i] = int(o & 0xffffu);
                p[2 * i + 1] = int(o >> 16);
            }
        }
        else
        {
            const int w0 = st >> 2, wl = (ns - 1) >> 2;
            const uint sh = uint(st & 3) * 8u;
            uint x[6];
            [ForceUnroll] for (int i = 0; i < 6; i++)
                x[i] = r1[clampi(w0 + i, 0, wl)];
            [ForceUnroll] for (int k = 0; k < 5; k++)
            {
                const uint v = funnel_r(x[k], x[k + 1], sh);
                [ForceUnroll] for (int t = 0; t < 4; t++)
                    if (4 * k + t < NS)
                        p[4 * k + t] = int((v >> uint(8 * t)) & 255u);
            }
        }
        [ForceUnroll] for (int r = 0; r < 4; r++)
        {
            const int dy = j - R - r;
            if (dy >= -R && dy <= R)
            {
                int s[16];
                if (W16)
                {
                    [ForceUnroll] for (int i = 0; i < 8; i++)
                    {
                        const uint w = c_src[sw + r * 36 + i];
                        s[2 * i] = int(w & 0xffffu);
                        s[2 * i + 1] = int(w >> 16);
                    }
                }
                else
                {
                    [ForceUnroll] for (int i = 0; i < 4; i++)
                    {
                        const uint w = c_src8[sw + r * 18 + i];
                        [ForceUnroll] for (int t = 0; t < 4; t++)
                            s[4 * i + t] = int((w >> uint(8 * t)) & 255u);
                    }
                }
                [ForceUnroll] for (int d = 0; d < D; d++)
                {
                    int a = 0;
                    [ForceUnroll] for (int k = 0; k < 16; k++)
                        a += abs(s[k] - p[k + d]);
                    acc[(dy + R) * D + d] += uint(a);
                }
            }
        }
    }
    [ForceUnroll] for (int i = 0; i < NP; i++)
    {
        uint v = acc[i];
        v += wave_xor(v, 1);
        v += wave_xor(v, 2);
        acc[i] = v;
    }
}

void refine9<let W16 : bool>(StructuredBuffer<uint> r1, int rb, int pitch, int ns, int sw, inout uint acc[9])
{
    if (!W16 && bytes_sad())
    {
        refine9b(r1, rb, pitch, ns, sw, acc);
        return;
    }
    if (!bytes_sad())
    {
        refine_s<W16, 1, 9>(r1, rb, pitch, ns, sw, acc);
        return;
    }
    [ForceUnroll] for (int i = 0; i < 9; i++)
        acc[i] = 0;
    [ForceUnroll] for (int j = 0; j < 6; j++)
    {
        const int st = rb + j * pitch;
        uint o[9], m[8];
        if (W16)
        {
            const int rw = st >> 1, wl = (ns - 1) >> 1;
            const uint sh = uint(st & 1) * 16u;
            uint sv[10];
            [ForceUnroll] for (int i = 0; i < 10; i++)
                sv[i] = r1[clampi(rw + i, 0, wl)];
            [ForceUnroll] for (int i = 0; i < 9; i++)
                o[i] = funnel_r(sv[i], sv[i + 1], sh);
        }
        else
        {
            const int w0 = st >> 2, wl = (ns - 1) >> 2;
            const uint sh = uint(st & 3) * 8u;
            uint x[6];
            [ForceUnroll] for (int i = 0; i < 6; i++)
                x[i] = r1[clampi(w0 + i, 0, wl)];
            [ForceUnroll] for (int k = 0; k < 5; k++)
            {
                const uint v = funnel_r(x[k], x[k + 1], sh);
                o[2 * k] = wid(v);
                if (2 * k + 1 < 9)
                    o[2 * k + 1] = wid(v >> 16);
            }
        }
        [ForceUnroll] for (int i = 0; i < 8; i++)
            m[i] = funnel_r(o[i], o[i + 1], 16u);
        [ForceUnroll] for (int r = 0; r < 4; r++)
        {
            const int dy = j - 1 - r;
            if (dy >= -1 && dy <= 1)
            {
                uint a0 = 0, a1 = 0, a2 = 0;
                [ForceUnroll] for (int i = 0; i < 8; i++)
                {
                    const uint s = csw<W16>(sw, r, i);
                    a0 = sada(a0, s, o[i]);
                    a1 = sada(a1, s, m[i]);
                    a2 = sada(a2, s, o[i + 1]);
                }
                acc[(dy + 1) * 3] += a0;
                acc[(dy + 1) * 3 + 1] += a1;
                acc[(dy + 1) * 3 + 2] += a2;
            }
        }
    }
    [ForceUnroll] for (int i = 0; i < 9; i++)
    {
        uint v = acc[i];
        v += wave_xor(v, 1);
        v += wave_xor(v, 2);
        acc[i] = v;
    }
}

// +-2 box of one block around (wx, wy), as refine9: 8 reference rows of 20 samples, all 25 positions accumulated.
// acc[(dy + 2) * 5 + dx + 2]; rb: sample index of the reference at (x0 + wx - 2, row - 2 + wy) of the thread's first row.
void refine25<let W16 : bool>(StructuredBuffer<uint> r1, int rb, int pitch, int ns, int sw, inout uint acc[25])
{
    if (!W16 && bytes_sad())
    {
        refine25b(r1, rb, pitch, ns, sw, acc);
        return;
    }
    if (!bytes_sad())
    {
        refine_s<W16, 2, 25>(r1, rb, pitch, ns, sw, acc);
        return;
    }
    [ForceUnroll] for (int i = 0; i < 25; i++)
        acc[i] = 0;
    [ForceUnroll] for (int j = 0; j < 8; j++)
    {
        const int st = rb + j * pitch;
        uint o[10], m[9];
        if (W16)
        {
            const int rw = st >> 1, wl = (ns - 1) >> 1;
            const uint sh = uint(st & 1) * 16u;
            uint sv[11];
            [ForceUnroll] for (int i = 0; i < 11; i++)
                sv[i] = r1[clampi(rw + i, 0, wl)];
            [ForceUnroll] for (int i = 0; i < 10; i++)
                o[i] = funnel_r(sv[i], sv[i + 1], sh);
        }
        else
        {
            const int w0 = st >> 2, wl = (ns - 1) >> 2;
            const uint sh = uint(st & 3) * 8u;
            uint x[6];
            [ForceUnroll] for (int i = 0; i < 6; i++)
                x[i] = r1[clampi(w0 + i, 0, wl)];
            [ForceUnroll] for (int k = 0; k < 5; k++)
            {
                const uint v = funnel_r(x[k], x[k + 1], sh);
                o[2 * k] = wid(v);
                o[2 * k + 1] = wid(v >> 16);
            }
        }
        [ForceUnroll] for (int i = 0; i < 9; i++)
            m[i] = funnel_r(o[i], o[i + 1], 16u);
        [ForceUnroll] for (int r = 0; r < 4; r++)
        {
            const int dy = j - 2 - r;
            if (dy >= -2 && dy <= 2)
            {
                uint a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0;
                [ForceUnroll] for (int i = 0; i < 8; i++)
                {
                    const uint s = csw<W16>(sw, r, i);
                    a0 = sada(a0, s, o[i]);
                    a1 = sada(a1, s, m[i]);
                    a2 = sada(a2, s, o[i + 1]);
                    a3 = sada(a3, s, m[i + 1]);
                    a4 = sada(a4, s, o[i + 2]);
                }
                acc[(dy + 2) * 5] += a0;
                acc[(dy + 2) * 5 + 1] += a1;
                acc[(dy + 2) * 5 + 2] += a2;
                acc[(dy + 2) * 5 + 3] += a3;
                acc[(dy + 2) * 5 + 4] += a4;
            }
        }
    }
    [ForceUnroll] for (int i = 0; i < 25; i++)
    {
        uint v = acc[i];
        v += wave_xor(v, 1);
        v += wave_xor(v, 2);
        acc[i] = v;
    }
}

// the SAD of one block at one position (4 threads per block, 4 rows each, summed over the 4 threads; every thread of the
// group calls it). rb: sample index of the reference at the position for the thread's first row; sw as refine9.
uint sad_pos<let W16 : bool>(StructuredBuffer<uint> r1, int rb, int pitch, int ns, int sw)
{
    uint acc = 0;
    if (!W16 && bytes_sad())
    {
        // 8-bit samples as bytes
        [ForceUnroll] for (int r = 0; r < 4; r++)
        {
            // 16 bytes from rb + r * pitch (word indices clamped to the plane)
            const int st = rb + r * pitch;
            const int w0 = st >> 2, wl = (ns - 1) >> 2;
            const uint sh = uint(st & 3) * 8u;
            uint x[5];
            [ForceUnroll] for (int k = 0; k < 5; k++)
                x[k] = r1[clampi(w0 + k, 0, wl)];
            [ForceUnroll] for (int k = 0; k < 4; k++)
                acc = sadb(acc, c_src[sw + r * 18 + k], funnel_r(x[k], x[k + 1], sh));
        }
        acc += wave_xor(acc, 1);
        acc += wave_xor(acc, 2);
        return acc;
    }
    [ForceUnroll] for (int r = 0; r < 4; r++)
    {
        const int st = rb + r * pitch;
        uint o[8];
        if (W16)
        {
            const int rw = st >> 1, wl = (ns - 1) >> 1;
            const uint sh = uint(st & 1) * 16u;
            uint sv[9];
            [ForceUnroll] for (int i = 0; i < 9; i++)
                sv[i] = r1[clampi(rw + i, 0, wl)];
            [ForceUnroll] for (int i = 0; i < 8; i++)
                o[i] = funnel_r(sv[i], sv[i + 1], sh);
        }
        else
        {
            const int w0 = st >> 2, wl = (ns - 1) >> 2;
            const uint sh = uint(st & 3) * 8u;
            uint x[5];
            [ForceUnroll] for (int i = 0; i < 5; i++)
                x[i] = r1[clampi(w0 + i, 0, wl)];
            [ForceUnroll] for (int k = 0; k < 4; k++)
            {
                const uint v = funnel_r(x[k], x[k + 1], sh);
                o[2 * k] = wid(v);
                o[2 * k + 1] = wid(v >> 16);
            }
        }
        [ForceUnroll] for (int i = 0; i < 8; i++)
            acc = sada(acc, csw<W16>(sw, r, i), o[i]);
    }
    acc += wave_xor(acc, 1);
    acc += wave_xor(acc, 2);
    return acc;
}

// the cost rules of block b of the tile, read from shared memory where they are used (fewer live registers)
BCtx tile_ctx(int b)
{
    BCtx c;
    const int p = c_bp[b], g = c_bg[b];
    c.px = pkx(p);
    c.py = pky(p);
    c.nlam = c_blam[b];
    c.gx = pkx(g);
    c.gy = pky(g);
    c.n = 5; // the spatial predictors: slots 1 .. 5 (-1: none)
    [ForceUnroll] for (int i = 0; i < 5; i++)
        c.c[i] = c_bsp[b * 5 + i];
    return c;
}

// the positions of a (2R + 1)^2 box around (wx, wy) whose SADs are in acc (in every thread of the block), spread over the
// block's 4 threads (every fourth position); the centre only when cen. The caller takes the minimum of the 4 (min4).
void box_eval<let R : int, let NP : int>(G1Args a, int b, Lim L, uint acc[NP], int part, int wx, int wy, bool on, bool cen,
    inout uint64_t best, inout uint bs)
{
    const int D = 2 * R + 1;
    [ForceUnroll] for (int i = 0; i < (NP + 3) / 4; i++)
    {
        const int q = part + 4 * i;
        uint sad = acc[0];
        [ForceUnroll] for (int k = 1; k < NP; k++)
            sad = q == k ? acc[k] : sad;
        const int dy = q / D - R, dx = q - (q / D) * D - R;
        const int vx = wx + dx, vy = wy + dy;
        if (on && q < NP && ((dx | dy) != 0 || cen) && L.ok(vx, vy))
        {
            const uint64_t k = cost_key(a, tile_ctx(b), sad, vx, vy);
            if (k < best)
            {
                best = k;
                bs = sad;
            }
        }
    }
}

[ForceInline] // the pair kernels call it twice: inlined, no call stack
void cells_body<let W16 : bool, let MODE : int>(uint3 gid, uint3 gtid, G1Args a, StructuredBuffer<uint4> s4, StructuredBuffer<uint> s1,
    StructuredBuffer<uint4> r4, StructuredBuffer<uint> r1, RWStructuredBuffer<int> pay)
{
    cells_body_c<W16, MODE, false, 0>(gid, gtid, a, s4, s1, r4, r1, s1, r1, pay);
}

// CH: with chroma (cs / cr: the source / reference super frame's buffer; the chroma samples are read from global memory)
[ForceInline]
void cells_body_c<let W16 : bool, let MODE : int, let CH : bool, let BK : int>(uint3 gid, uint3 gtid, G1Args a, StructuredBuffer<uint4> s4,
    StructuredBuffer<uint> s1, StructuredBuffer<uint4> r4, StructuredBuffer<uint> r1, StructuredBuffer<uint> cs,
    StructuredBuffer<uint> cr, RWStructuredBuffer<int> pay)
{
    const int tid = int(gtid.x), tx = int(gid.x), ty = int(gid.y);
    const int X0 = tx * 64, Y0 = ty * 64;
    const int PB = MODE * 8;
    uint64_t tph = G1_PH ? g1_clock() : 0;
    if (G1_PH && tid == 0)
        g1_ph_add(PB + 7, 1, pay, a.o_ph);
    for (int i = tid; i < HS; i += 256)
    {
        c_u[i] = ~0u;
        if (i < HS / 4)
            c_hc[i] = 0u;
    }
    if (tid == 0)
        c_nocc = 0;
    for (int i = tid; i < 72 * 9; i += 256)
    {
        const int r = i / 9, c = i - r * 9;
        if (src8<W16>())
        {
            const uint2 v = load8b(s1, a.org + (Y0 + r) * a.pitch + X0 + c * 8, a.ns);
            const int o = r * 18 + c * 2;
            c_src8[o] = v.x;
            c_src8[o + 1] = v.y;
        }
        else if (W16 || !bytes_sad())
        {
            const uint4 v = load8<W16>(s4, s1, a.org + (Y0 + r) * a.pitch + X0 + c * 8, a.ns);
            const int o = r * 36 + c * 4;
            c_src[o] = v.x;
            c_src[o + 1] = v.y;
            c_src[o + 2] = v.z;
            c_src[o + 3] = v.w;
        }
        else
        {
            const uint2 v = load8b(s1, a.org + (Y0 + r) * a.pitch + X0 + c * 8, a.ns);
            const int o = r * 18 + c * 2;
            c_src[o] = v.x;
            c_src[o + 1] = v.y;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    g1_ph(PB + 0, tid, tph, pay, a.o_ph);
    uint64_t tsub = tph;

    // candidates of the tile's blocks into the hash. 4 threads per block gather its 8 candidate slots with one round of
    // loads: the predictor (interpolated from 4 blocks of the level above, one per thread), 2 x the parent block's vector
    // and its 4 neighbours, zero, the global vector (each clamped; -1: none); then each thread enters its 2 slots that no
    // earlier slot of the block repeats (the candidate list of make_cands)
    int gx, gy;
    global_of(a, pay, gx, gy);
    {
        const int kb = tid >> 2, kp = tid & 3;
        const int bx = tx * 8 + (kb & 7), by = ty * 8 + (kb >> 3);
        const bool kv = bx < a.nbx && by < a.nby;
        const Lim L = lim_of(a, bx * 8, by * 8);
        const IpBlk w = interp_blocks(a, bx, by);
        const int ib = kp == 0 ? w.b1 : (kp == 1 ? w.b2 : (kp == 2 ? w.b3 : w.b4));
        const int cbx = min(bx >> 1, a.cnbx - 1), cby = min(by >> 1, a.cnby - 1);
        const int o = a.o_cpay + 1 + 3 * (cby * a.cnbx + cbx);
        // this thread's vector loads: the parent (thread 0), left / right (1), top / bottom (2)
        int qa = o, qb = o;
        bool va = kp == 0, vb = false;
        if (kp == 1)
        {
            qa = o - 3;
            va = cbx > 0;
            qb = o + 3;
            vb = cbx + 1 < a.cnbx;
        }
        else if (kp == 2)
        {
            qa = o - 3 * a.cnbx;
            va = cby > 0;
            qb = o + 3 * a.cnbx;
            vb = cby + 1 < a.cnby;
        }
        int ix = 0, iy = 0, isd = 0, vax = 0, vay = 0, vbx = 0, vby = 0;
        if (kv)
        {
            const int io = a.o_cpay + 1 + 3 * ib;
            ix = pay[io];
            iy = pay[io + 1];
            isd = pay[io + 2];
            if (va)
            {
                vax = pay[qa];
                vay = pay[qa + 1];
            }
            if (vb)
            {
                vbx = pay[qb];
                vby = pay[qb + 1];
            }
        }
        // the other three blocks' values of the predictor into thread 0 (every lane shuffles)
        const int x2 = int(wave_xor(uint(ix), 1)), y2 = int(wave_xor(uint(iy), 1)), s2 = int(wave_xor(uint(isd), 1));
        const int x3 = int(wave_xor(uint(ix), 2)), y3 = int(wave_xor(uint(iy), 2)), s3 = int(wave_xor(uint(isd), 2));
        const int x4 = int(wave_xor(uint(ix), 3)), y4 = int(wave_xor(uint(iy), 3)), s4v = int(wave_xor(uint(isd), 3));
        const int sc = 2 * a.pel; // the level above's vectors in this level's units
        int ca = -1, cb = -1;     // this thread's slots 2 kp, 2 kp + 1
        if (kv)
        {
            if (kp == 0)
            {
                int ip, jp, ps;
                interp_of(a, w, ix, iy, uint(isd), x2, y2, uint(s2), x3, y3, uint(s3), x4, y4, uint(s4v), ip, jp, ps);
                const int px = clampi(ip, L.l0, L.l1 - 1), py = clampi(jp, L.l2, L.l3 - 1);
                c_bp[kb] = pk16(px, py);
                c_blam[kb] = calc_nlambda_int(a.lambda, a.lsad, ps, by == 0 ? 1 : 0);
                ca = vcode(px, py);
                cb = vcode(clampi(sc * vax, L.l0, L.l1 - 1), clampi(sc * vay, L.l2, L.l3 - 1));
                c_bsp[kb * 5] = cb;
            }
            else if (kp < 3)
            {
                if (va)
                    ca = vcode(clampi(sc * vax, L.l0, L.l1 - 1), clampi(sc * vay, L.l2, L.l3 - 1));
                if (vb)
                    cb = vcode(clampi(sc * vbx, L.l0, L.l1 - 1), clampi(sc * vby, L.l2, L.l3 - 1));
                c_bsp[kb * 5 + 2 * kp - 1] = ca;
                c_bsp[kb * 5 + 2 * kp] = cb;
            }
            else
            {
                const int ggx = clampi(gx, L.l0, L.l1 - 1), ggy = clampi(gy, L.l2, L.l3 - 1);
                c_bg[kb] = pk16(ggx, ggy);
                ca = vcode(clampi(0, L.l0, L.l1 - 1), clampi(a.fsh, L.l2, L.l3 - 1));
                cb = a.o_cgk >= 0 ? vcode(ggx, ggy) : -1;
            }
            c_u[CU_CAND + kb * 8 + 2 * kp] = uint(ca);
            c_u[CU_CAND + kb * 8 + 2 * kp + 1] = uint(cb);
        }
        g1_ph(16 + PB + 0, tid, tsub, pay, a.o_ph);
        GroupMemoryBarrierWithGroupSync();
        if (kv)
        {
            // a loop, not unrolled: hinsert inlined once (unrolled, the Vulkan compiler held ~25 more registers)
            [loop] for (int h = 0; h < 2; h++)
            {
                const int sl = 2 * kp + h, c = h == 0 ? ca : cb;
                bool dup = c < 0;
                [ForceUnroll] for (int j = 0; j < 7; j++)
                    dup = dup || (j < sl && int(c_u[CU_CAND + kb * 8 + j]) == c);
                if (!dup)
                    hinsert(c);
            }
        }
        g1_ph(16 + PB + 1, tid, tsub, pay, a.o_ph);
    }
    GroupMemoryBarrierWithGroupSync();
    g1_ph(PB + 1, tid, tph, pay, a.o_ph);

    // the UP most frequent candidates (rank by key comparison: the order of the hash list does not matter)
    const int nocc = c_nocc;
    for (int i = tid; i < nocc; i += 256)
    {
        const uint h = c_u[CU_HL + i];
        const int e = int(c_u[h]);
        const uint mk = rkey(hcount(h), e);
        int r = 0;
        for (int j = 0; j < nocc; j++)
        {
            const uint h2 = c_u[CU_HL + j];
            const int e2 = int(c_u[h2]);
            r += rless(rkey(hcount(h2), e2), e2, mk, e) ? 1 : 0;
        }
        if (r < UP)
            c_uvec[r] = e;
    }
    GroupMemoryBarrierWithGroupSync();
    g1_ph(PB + 2, tid, tph, pay, a.o_ph);
    const int nu = min(nocc, UP);

    // cell SADs of the union vectors
    for (int item = tid; item < nu * 81; item += 256)
    {
        const int q = item / 81, cell = item - q * 81, cy = cell / 9, cx = cell - cy * 9;
        const int c = c_uvec[q], vx = cvx(c), vy = cvy(c);
        const int xa = X0 + cx * 8 + vx + a.hpad, ya = Y0 + cy * 8 + vy + a.vpad; // in the padded plane
        uint acc = 0x3FFFFFFFu; // outside the plane: no block may use it (its vector is out of its limits)
        if (xa >= 0 && xa + 8 <= a.pitch && ya >= 0 && ya + 8 <= a.eh)
        {
            acc = 0;
            if (src8<W16>())
            {
                // 8-bit samples on packed half lanes (as refine_h): two sums of 8 differences per lane over 4 rows
                [ForceUnroll] for (int k4 = 0; k4 < 8; k4 += 4)
                {
                    half2 ha = half2(half(0.0), half(0.0)), hb = ha;
                    [ForceUnroll] for (int kk = 0; kk < 4; kk++)
                    {
                        const int k = k4 + kk;
                        const uint2 r = load8b(r1, (ya + k) * a.pitch + xa, a.ns);
                        const int sb = (cy * 8 + k) * 18 + cx * 2;
                        const uint s0 = c_src8[sb], s1 = c_src8[sb + 1];
                        ha += abs(bit_cast<half2>(hw2(s0)) - bit_cast<half2>(hw2(r.x)));
                        hb += abs(bit_cast<half2>(hw2(s0 >> 16)) - bit_cast<half2>(hw2(r.x >> 16)));
                        ha += abs(bit_cast<half2>(hw2(s1)) - bit_cast<half2>(hw2(r.y)));
                        hb += abs(bit_cast<half2>(hw2(s1 >> 16)) - bit_cast<half2>(hw2(r.y >> 16)));
                    }
                    acc += uint(float(ha.x)) + uint(float(ha.y)) + uint(float(hb.x)) + uint(float(hb.y));
                }
            }
            else
            {
                for (int k = 0; k < 8; k++)
                {
                    if (W16)
                    {
                        const uint4 r = load8<W16>(r4, r1, (ya + k) * a.pitch + xa, a.ns);
                        const int sb = (cy * 8 + k) * 36 + cx * 4;
                        acc = sada(sada(sada(sada(acc, csw<W16>(sb, 0, 0), r.x), csw<W16>(sb, 0, 1), r.y),
                            csw<W16>(sb, 0, 2), r.z), csw<W16>(sb, 0, 3), r.w);
                    }
                    else
                    {
                        const uint2 r = load8b(r1, (ya + k) * a.pitch + xa, a.ns);
                        const int sb = (cy * 8 + k) * 18 + cx * 2;
                        acc = sadb(sadb(acc, c_src[sb], r.x), c_src[sb + 1], r.y);
                    }
                }
            }
        }
        c_u[item] = acc;
        if (CH)
            c_cu[item] = csad_cell<W16>(cs, cr, a, X0 + cx * 8, Y0 + cy * 8, vx, vy);
    }
    GroupMemoryBarrierWithGroupSync();
    g1_ph(PB + 3, tid, tph, pay, a.o_ph);
    tsub = tph;

    // best union vector of each block (4 threads per block)
    const int b = tid >> 2, part = tid & 3, cbx = tx * 8 + (b & 7), cby = ty * 8 + (b >> 3);
    const bool cvalid = cbx < a.nbx && cby < a.nby;
    const int c0 = (b >> 3) * 9 + (b & 7), x0 = cbx * 8, y0 = cby * 8;
    const Lim L = lim_of(a, x0, y0);
    const int px = cvalid ? pkx(c_bp[b]) : 0, py = cvalid ? pky(c_bp[b]) : 0;
    uint64_t best = ~0ull;
    uint bs = 0;
    if (cvalid)
        for (int q = part; q < nu; q += 4)
        {
            const int c = c_uvec[q], vx = cvx(c), vy = cvy(c);
            if (!L.ok(vx, vy))
                continue;
            const int o = q * 81 + c0;
            uint sad = c_u[o] + c_u[o + 1] + c_u[o + 9] + c_u[o + 10];
            if (CH)
                sad += cscale(a, c_cu[o] + c_cu[o + 1] + c_cu[o + 9] + c_cu[o + 10]);
            const uint64_t k = cost_key(a, tile_ctx(b), sad, vx, vy);
            if (k < best)
            {
                best = k;
                bs = sad;
            }
        }
    min4(best, bs);
    // no union vector within the block's limits: the search around its predictor, centre included
    const bool none = best == ~0ull;
    const int wx = cvalid ? (none ? px : cvx(key_code(best))) : 0;
    const int wy = cvalid ? (none ? py : cvy(key_code(best))) : 0;
    const bool wide = (W16 || !bytes_sad()) && !src8<W16>(); // 16-bit lanes (36 words per row) or bytes (18)
    const int sw = wide ? ((b >> 3) * 8 + part * 4) * 36 + (b & 7) * 4 : ((b >> 3) * 8 + part * 4) * 18 + (b & 7) * 2;
    g1_ph(16 + PB + 2, tid, tsub, pay, a.o_ph);
    if (MODE == 0)
    {
        // +-1 box
        uint acc[9];
        refine9<W16>(r1, a.org + (y0 + part * 4 - 1 + wy) * a.pitch + x0 + wx - 1, a.pitch, a.ns, sw, acc);
        if (CH)
            [ForceUnroll] for (int k = 0; k < 9; k++)
                acc[k] += csad_q<W16>(cs, cr, a, x0, y0, part, wx + k % 3 - 1, wy + k / 3 - 1);
        g1_ph(16 + PB + 3, tid, tsub, pay, a.o_ph);
        box_eval<1, 9>(a, b, L, acc, part, wx, wy, cvalid, none, best, bs);
        min4(best, bs);
    }
    else if (MODE == 1)
    {
        // +-2 box (exhaustive)
        uint acc[25];
        refine25<W16>(r1, a.org + (y0 + part * 4 - 2 + wy) * a.pitch + x0 + wx - 2, a.pitch, a.ns, sw, acc);
        if (CH)
            [ForceUnroll] for (int k = 0; k < 25; k++)
                acc[k] += csad_q<W16>(cs, cr, a, x0, y0, part, wx + k % 5 - 2, wy + k / 5 - 2);
        g1_ph(16 + PB + 3, tid, tsub, pay, a.o_ph);
        box_eval<2, 25>(a, b, L, acc, part, wx, wy, cvalid, none, best, bs);
        min4(best, bs);
    }
    else
    {
        // any radius, every type, one position at a time. Every thread of the wave runs every step (the SADs are
        // summed with wave shuffles): the trip counts depend only on the level's arguments (the step searches: on
        // wave maxima), a block whose walk has ended (or an invalid block) still computes the SADs and ignores them.
        const int rb0 = a.org + (y0 + part * 4) * a.pitch + x0; // the thread's first row at vector zero
        {
            uint sad = sad_pos<W16>(r1, rb0 + wy * a.pitch + wx, a.pitch, a.ns, sw);
            if (CH)
                sad += csad_q<W16>(cs, cr, a, x0, y0, part, wx, wy);
            if (cvalid && none)
            {
                best = cost_key(a, tile_ctx(b), sad, wx, wy);
                bs = sad;
            }
        }
        if (pat_type(a))
        {
            // UMH / line: the pattern around (wx, wy) (a fixed centre); a position outside the limits loads the
            // centre and is ignored (no reads far outside the plane)
            const int np = pat_np(a);
            for (int q = 0; q < np; q++)
            {
                const int2 o = pat_off(a, q);
                const bool ok = cvalid && L.ok(wx + o.x, wy + o.y);
                const int vx = ok ? wx + o.x : wx, vy = ok ? wy + o.y : wy;
                uint sad = sad_pos<W16>(r1, rb0 + vy * a.pitch + vx, a.pitch, a.ns, sw);
                if (CH)
                    sad += csad_q<W16>(cs, cr, a, x0, y0, part, vx, vy);
                if (ok)
                {
                    const uint64_t k = cost_key(a, tile_ctx(b), sad, vx, vy);
                    if (k < best)
                    {
                        best = k;
                        bs = sad;
                    }
                }
            }
        }
        // the centre of the walk / box: the best so far (type 3 / 4: (wx, wy); type 5: the best of the UMH pattern)
        const int ex = (a.st == 5 && cvalid) ? cvx(key_code(best)) : wx;
        const int ey = (a.st == 5 && cvalid) ? cvy(key_code(best)) : wy;
        if (a.st < 3)
        {
            // the step searches: the wave runs as long as one of its blocks walks, each step as many positions as
            // the wave's largest step; a block that is done (or invalid) loads its best and ignores the SADs
            PS ps = ps_init(a);
            bool act = cvalid && ps.len > 0;
            for (int n = 0; n < PS_CAP; n++)
            {
                if (wave_max_i(act ? 1 : 0) == 0)
                    break;
                const int cx = act ? cvx(key_code(best)) : wx, cy = act ? cvy(key_code(best)) : wy;
                const uint64_t k0 = best;
                const uint s0 = bs;
                const int np = wave_max_i(act ? ps_np(ps) : 0);
                for (int j = 0; j < np; j++)
                {
                    const int3 o = ps_off(ps, j);
                    const bool ok = act && o.z != 0 && L.ok(cx + o.x, cy + o.y);
                    const int vx = ok ? cx + o.x : cx, vy = ok ? cy + o.y : cy;
                    uint sad = sad_pos<W16>(r1, rb0 + vy * a.pitch + vx, a.pitch, a.ns, sw);
                    if (CH)
                        sad += csad_q<W16>(cs, cr, a, x0, y0, part, vx, vy);
                    if (ok)
                    {
                        const uint64_t k = cost_key(a, tile_ctx(b), sad, vx, vy);
                        if (k < best)
                        {
                            best = k;
                            bs = sad;
                        }
                    }
                }
                if (act)
                {
                    const bool imp = ps_take(best, bs, k0, s0);
                    ps_next(ps, imp, cvx(key_code(best)) - cx, cvy(key_code(best)) - cy);
                    act = ps.len > 0;
                }
            }
        }
        else if (hex_walk(a))
        {
            bool act = cvalid;
            int cx = ex, cy = ey;
            const uint64_t k0 = best;
            for (int d = 0; d < 6; d++)
            {
                const int vx = cx + hex_dx(d), vy = cy + hex_dy(d);
                uint sad = sad_pos<W16>(r1, rb0 + vy * a.pitch + vx, a.pitch, a.ns, sw);
                if (CH)
                    sad += csad_q<W16>(cs, cr, a, x0, y0, part, vx, vy);
                if (act && L.ok(vx, vy))
                {
                    const uint64_t k = cost_key(a, tile_ctx(b), sad, vx, vy);
                    if (k < best)
                    {
                        best = k;
                        bs = sad;
                    }
                }
            }
            int dir = 0;
            if (best == k0)
                act = false;
            else if (act)
                dir = hex_dir(cvx(key_code(best)) - cx, cvy(key_code(best)) - cy);
            for (int i = 1; i < a.rad / 2; i++)
            {
                if (act)
                {
                    cx = cvx(key_code(best));
                    cy = cvy(key_code(best));
                }
                const uint64_t k1 = best;
                for (int t = 0; t < 3; t++)
                {
                    const int d = (dir + 5 + t) % 6;
                    const int vx = cx + hex_dx(d), vy = cy + hex_dy(d);
                    uint sad = sad_pos<W16>(r1, rb0 + vy * a.pitch + vx, a.pitch, a.ns, sw);
                    if (CH)
                        sad += csad_q<W16>(cs, cr, a, x0, y0, part, vx, vy);
                    if (act && L.ok(vx, vy))
                    {
                        const uint64_t k = cost_key(a, tile_ctx(b), sad, vx, vy);
                        if (k < best)
                        {
                            best = k;
                            bs = sad;
                        }
                    }
                }
                if (act)
                {
                    if (best == k1)
                        act = false;
                    else
                        dir = hex_dir(cvx(key_code(best)) - cx, cvy(key_code(best)) - cy);
                }
            }
            // the square refine around the end of the walk
            const int sx = cvalid ? cvx(key_code(best)) : 0, sy = cvalid ? cvy(key_code(best)) : 0;
            uint acc[9];
            refine9<W16>(r1, a.org + (y0 + part * 4 - 1 + sy) * a.pitch + x0 + sx - 1, a.pitch, a.ns, sw, acc);
            if (CH)
                [ForceUnroll] for (int k = 0; k < 9; k++)
                    acc[k] += csad_q<W16>(cs, cr, a, x0, y0, part, sx + k % 3 - 1, sy + k / 3 - 1);
            box_eval<1, 9>(a, b, L, acc, part, sx, sy, cvalid, false, best, bs);
            min4(best, bs);
        }
        else if (a.st <= 5)
        {
            // exhaustive +-rad around the fixed centre (ex, ey) (type 5 radius 1: the square refine)
            const int D = 2 * a.rad + 1, np = D * D;
            for (int q = 0; q < np; q++)
            {
                const int dyo = q / D - a.rad, dxo = q - (q / D) * D - a.rad;
                const int vx = ex + dxo, vy = ey + dyo;
                uint sad = sad_pos<W16>(r1, rb0 + vy * a.pitch + vx, a.pitch, a.ns, sw);
                if (CH)
                    sad += csad_q<W16>(cs, cr, a, x0, y0, part, vx, vy);
                if (cvalid && (dxo | dyo) != 0 && L.ok(vx, vy))
                {
                    const uint64_t k = cost_key(a, tile_ctx(b), sad, vx, vy);
                    if (k < best)
                    {
                        best = k;
                        bs = sad;
                    }
                }
            }
        }
    }
    g1_ph(16 + PB + 4, tid, tsub, pay, a.o_ph);
    if (part == 0)
    {
        const int code = key_code(best);
        c_u[CU_FC + b] = cvalid ? uint(code) : ~0u;
        if (cvalid)
            put_vec(a, pay, cby * a.nbx + cbx, code, bs);
    }
    if (G1_PH)
    {
        GroupMemoryBarrierWithGroupSync();
        g1_ph(PB + 4, tid, tph, pay, a.o_ph);
    }
    if (tx == 0 && ty == 0 && tid == 0)
    {
        pay[a.o_pay] = a.nbx * a.nby * 3 + 1;
        if (a.words > 0)
        {
            pay[0] = a.words;
            pay[1] = 1;
        }
    }
    if (a.o_bins >= 0)
    {
        GroupMemoryBarrierWithGroupSync();
        if (tid < 64)
        {
            // one vote per distinct vector of the tile
            const int c = int(c_u[CU_FC + tid]);
            int n = 0;
            bool first = true;
            for (int j = 0; j < 64; j++)
                if (int(c_u[CU_FC + j]) == c)
                {
                    n++;
                    if (j < tid)
                        first = false;
                }
            if (c >= 0 && first)
                hist_add(a, pay, c, n);
        }
        if (G1_PH)
        {
            GroupMemoryBarrierWithGroupSync();
            g1_ph(PB + 5, tid, tph, pay, a.o_ph);
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_cells(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform RWStructuredBuffer<int> pay)
{
    cells_body<false, 0>(gid, gtid, a, s4, s1, r4, r1, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_cells_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform RWStructuredBuffer<int> pay)
{
    cells_body<true, 0>(gid, gtid, a, s4, s1, r4, r1, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_cells_b2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform RWStructuredBuffer<int> pay)
{
    cells_body<false, 1>(gid, gtid, a, s4, s1, r4, r1, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_cells_b2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform RWStructuredBuffer<int> pay)
{
    cells_body<true, 1>(gid, gtid, a, s4, s1, r4, r1, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_cells_g(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform RWStructuredBuffer<int> pay)
{
    cells_body<false, 2>(gid, gtid, a, s4, s1, r4, r1, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_cells_g_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform RWStructuredBuffer<int> pay)
{
    cells_body<true, 2>(gid, gtid, a, s4, s1, r4, r1, pay);
}

// ---- bad-block rescue after level 0 ------------------------------------------------------------------------------

groupshared uint l_mask[32];
groupshared uint l_sad[1024];
groupshared int l_blk[1024];
groupshared int l_cnt;
groupshared uint l_any;

// scan position sidx of MAnalyse's order (rows top to bottom; with meander the odd rows right to left) -> block index
int scan_blk(G1Args a, int sidx)
{
    const int row = sidx / a.nbx;
    int col = sidx - row * a.nbx;
    if (a.meander != 0 && (row & 1) != 0)
        col = a.nbx - 1 - col;
    return row * a.nbx + col;
}

// a candidate of the rescue: from the third block on, SAD above bsad (the lowest threshold)
bool bad_cand(G1Args a, RWStructuredBuffer<int> pay, int b)
{
    const int sad = pay[a.o_pay + 1 + 3 * b + 2];
    return b > 1 && (a.bsad < 0 || sad > a.bsad);
}

// the list of the blocks to rescue (one group): in MAnalyse's scan order from the third block of the plane on, a block
// is rescued when its SAD exceeds bsad + bsad * (blocks rescued before it) / 16. Each thread first tests its 32 blocks
// of a span of 32768 scan positions with independent loads (chunk c of 1024 positions: bit c); only the chunks with
// candidates (usually none) are then walked in scan order by one thread.
[ForceInline] // the pair kernels call it twice: inlined, no call stack
void bsel_body(uint3 gtid, G1Args a, RWStructuredBuffer<int> pay)
{
    const int tid = int(gtid.x), nblk = a.nbx * a.nby;
    // no candidate at all (the flag put_vec sets at level 0): an empty list without the scan
    if (ld_cg(pay, a.o_list) == 0)
        return; // the same in every thread; the count word is already 0
    if (tid == 0)
        l_cnt = 0;
    for (int span = 0; span < nblk; span += 32768) // the same trip count in every thread
    {
        if (tid == 0)
            l_any = 0;
        uint fl = 0;
        [ForceUnroll] for (int c = 0; c < 32; c++)
        {
            const int sidx = span + c * 1024 + tid;
            if (sidx < nblk && bad_cand(a, pay, scan_blk(a, sidx)))
                fl |= 1u << uint(c);
        }
        GroupMemoryBarrierWithGroupSync();
        if (fl != 0u)
            InterlockedOr(l_any, fl);
        GroupMemoryBarrierWithGroupSync();
        uint chunks = l_any; // the same in every thread
        while (chunks != 0u)
        {
            const int c = int(firstbitlow(chunks));
            chunks &= chunks - 1u;
            if (tid < 32)
                l_mask[tid] = 0;
            GroupMemoryBarrierWithGroupSync();
            if (((fl >> uint(c)) & 1u) != 0)
            {
                const int b = scan_blk(a, span + c * 1024 + tid);
                l_sad[tid] = uint(pay[a.o_pay + 1 + 3 * b + 2]);
                l_blk[tid] = b;
                InterlockedOr(l_mask[tid >> 5], 1u << uint(tid & 31));
            }
            GroupMemoryBarrierWithGroupSync();
            if (tid == 0)
            {
                int cnt = l_cnt;
                for (int w = 0; w < 32; w++)
                {
                    uint m = l_mask[w];
                    while (m != 0u)
                    {
                        const int i = w * 32 + int(firstbitlow(m));
                        m &= m - 1u;
                        const int64_t thr = int64_t(a.bsad) + (int64_t(a.bsad) * int64_t(cnt)) / 16;
                        if (int64_t(int(l_sad[i])) > thr)
                        {
                            pay[a.o_list + 1 + cnt] = l_blk[i];
                            cnt++;
                        }
                    }
                }
                l_cnt = cnt;
            }
            GroupMemoryBarrierWithGroupSync();
        }
        GroupMemoryBarrierWithGroupSync(); // l_any read by every thread before the next span clears it
    }
    if (tid == 0)
        pay[a.o_list] = l_cnt;
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void k_g1_bsel(uint3 gtid : SV_GroupThreadID, uniform G1Args a, uniform RWStructuredBuffer<int> pay)
{
    bsel_body(gtid, a, pay);
}

static const int BG = 64;     // threads per group of k_g1_bres
static const int BGRID = 128; // groups of k_g1_bres (the host dispatches exactly this many)

groupshared uint e_src[512];  // the block's source samples (16 rows of 8 words; BK 1: the four quadrants)
groupshared uint64_t e_key[2];
groupshared uint e_sad[2];
groupshared int e_ctx[11];    // the block's cost rules (BCtx)
groupshared int e_blk;

BCtx bres_ctx()
{
    BCtx c;
    c.px = e_ctx[0];
    c.py = e_ctx[1];
    c.nlam = e_ctx[2];
    c.gx = e_ctx[3];
    c.gy = e_ctx[4];
    c.n = e_ctx[5];
    [ForceUnroll] for (int i = 0; i < 5; i++)
        c.c[i] = e_ctx[6 + i];
    return c;
}

// the full SAD of the listed block at (vx, vy) by one thread
// (P2: vectors in half samples, the sub-sample plane of the vector's fractions; threads of a wave may take different
// planes, the branch holds no wave operation or barrier)
// the doubled SATD of 4 rows of 8 samples of the listed block (one thread): the source rows at the words o, o + 8,
// o + 16, o + 24 of e_src, the reference rows from the sample index rb (at vector 0) on
uint bres_satd4<let W16 : bool, let PEL : int>(REF_PARAMS, G1Args a, int o, int rb, int vx, int vy)
{
    uint4 s[4], r[4];
    [ForceUnroll] for (int i = 0; i < 4; i++)
    {
        const int w = o + 8 * i;
        s[i] = uint4(e_src[w], e_src[w + 1], e_src[w + 2], e_src[w + 3]);
        r[i] = load_ref<W16, PEL>(REF_ARGS, a, rb + i * a.pitch, vx, vy);
    }
    return satd_rows4(s[0], s[1], s[2], s[3], r[0], r[1], r[2], r[3]);
}

// dct 6 .. 10: the mix parts (see mix_lane) of 4 rows of 8 samples of the listed block (one thread; as bres_satd4)
uint4 bres_mix4<let W16 : bool, let PEL : int>(REF_PARAMS, G1Args a, int o, int rb, int vx, int vy)
{
    uint4 s[4], r[4];
    uint4 acc = uint4(0, 0, 0, 0);
    [ForceUnroll] for (int i = 0; i < 4; i++)
    {
        const int w = o + 8 * i;
        s[i] = uint4(e_src[w], e_src[w + 1], e_src[w + 2], e_src[w + 3]);
        r[i] = load_ref<W16, PEL>(REF_ARGS, a, rb + i * a.pitch, vx, vy);
        acc.y += sad4(s[i], r[i]);
        acc.z += lsum8(s[i]);
        acc.w += lsum8(r[i]);
    }
    acc.x = satd_rows4(s[0], s[1], s[2], s[3], r[0], r[1], r[2], r[3]);
    return acc;
}

// dct 6 .. 10: the luma cost of the listed block at (vx, vy) by one thread (the blocks of bres_sad's SATD branch)
uint bres_mix<let W16 : bool, let PEL : int, let BK : int>(REF_PARAMS, G1Args a, int x0, int y0, int vx, int vy)
{
    uint4 acc = uint4(0, 0, 0, 0);
    if (BK == 2)
    {
        for (int r = 0; r < a.bszV; r += 4)
            acc += bres_mix4<W16, PEL>(REF_ARGS, a, r * 8, a.org + (y0 + r) * a.pitch + x0, vx, vy);
        return mix_fin(a, acc);
    }
    [ForceUnroll] for (int k = 0; k < (BK == 1 ? 4 : 1); k++)
    {
        const int hq = min(16, a.bszV - 16 * (k >> 1)), wq = a.bsz - 16 * (k & 1);
        if (hq <= 0 || wq <= 0)
            continue;
        const int xq = x0 + 16 * (k & 1), yq = y0 + 16 * (k >> 1);
        for (int r = 0; r < hq; r += 4)
        {
            const int rb = a.org + (yq + r) * a.pitch + xq;
            const int o = k * 128 + r * 8;
            acc += bres_mix4<W16, PEL>(REF_ARGS, a, o, rb, vx, vy);
            if (wq > 8)
                acc += bres_mix4<W16, PEL>(REF_ARGS, a, o + 4, rb + 8, vx, vy);
        }
    }
    return mix_fin(a, acc);
}

uint bres_sad<let W16 : bool, let PEL : int, let BK : int, let DCT : int>(REF_PARAMS, G1Args a, int x0, int y0, int vx, int vy)
{
    uint acc = 0;
    if (DCT != 0 && mix_on(a))
        return bres_mix<W16, PEL, BK>(REF_ARGS, a, x0, y0, vx, vy);
    if (DCT != 0)
    {
        // SATD: rows in groups of 4 (the block height is a multiple of 4), 8 columns at a time
        if (BK == 2)
        {
            for (int r = 0; r < a.bszV; r += 4)
                acc += bres_satd4<W16, PEL>(REF_ARGS, a, r * 8, a.org + (y0 + r) * a.pitch + x0, vx, vy);
            return acc >> 1;
        }
        [ForceUnroll] for (int k = 0; k < (BK == 1 ? 4 : 1); k++)
        {
            const int hq = min(16, a.bszV - 16 * (k >> 1)), wq = a.bsz - 16 * (k & 1);
            if (hq <= 0 || wq <= 0)
                continue;
            const int xq = x0 + 16 * (k & 1), yq = y0 + 16 * (k >> 1);
            for (int r = 0; r < hq; r += 4)
            {
                const int rb = a.org + (yq + r) * a.pitch + xq;
                const int o = k * 128 + r * 8;
                acc += bres_satd4<W16, PEL>(REF_ARGS, a, o, rb, vx, vy);
                if (wq > 8)
                    acc += bres_satd4<W16, PEL>(REF_ARGS, a, o + 4, rb + 8, vx, vy);
            }
        }
        return acc >> 1;
    }
    if (BK == 2)
    {
        // 8x8 (8 x bszV): the first 8 samples of the 16x16 source rows 0 .. 7 in e_src
        for (int r = 0; r < a.bszV; r++)
        {
            const int o = r * 8;
            acc += sad4(uint4(e_src[o], e_src[o + 1], e_src[o + 2], e_src[o + 3]),
                load_ref<W16, PEL>(REF_ARGS, a, a.org + (y0 + r) * a.pitch + x0, vx, vy));
        }
        return acc;
    }
    [ForceUnroll] for (int k = 0; k < (BK == 1 ? 4 : 1); k++) // BK 1: the four 16x16 quadrants (128 words each in e_src)
    {
        // the quadrant's rows and columns inside the block (rectangular blocks)
        const int hq = min(16, a.bszV - 16 * (k >> 1)), wq = a.bsz - 16 * (k & 1);
        if (hq <= 0 || wq <= 0)
            continue;
        const int xq = x0 + 16 * (k & 1), yq = y0 + 16 * (k >> 1);
        for (int r = 0; r < hq; r++)
        {
            const int rb = a.org + (yq + r) * a.pitch + xq;
            const uint4 p = load_ref<W16, PEL>(REF_ARGS, a, rb, vx, vy);
            const int o = k * 128 + r * 8;
            acc += sad4(uint4(e_src[o], e_src[o + 1], e_src[o + 2], e_src[o + 3]), p);
            if (wq > 8)
            {
                const uint4 q = load_ref<W16, PEL>(REF_ARGS, a, rb + 8, vx, vy);
                acc += sad4(uint4(e_src[o + 4], e_src[o + 5], e_src[o + 6], e_src[o + 7]), q);
            }
        }
    }
    return acc;
}

// the lowest key of the group (every thread gets it); every thread calls it (32-lane waves, as everywhere here)
void bres_min(int tid, inout uint64_t best, inout uint bsad)
{
    [ForceUnroll] for (int m = 1; m < 32; m <<= 1)
    {
        const uint64_t ok = wave_xor64(best, m);
        const uint os = wave_xor(bsad, m);
        if (ok < best)
        {
            best = ok;
            bsad = os;
        }
    }
    if ((tid & 31) == 0)
    {
        e_key[tid >> 5] = best;
        e_sad[tid >> 5] = bsad;
    }
    GroupMemoryBarrierWithGroupSync();
    const uint64_t k0 = e_key[0], k1 = e_key[1];
    bsad = k0 < k1 ? e_sad[0] : e_sad[1];
    best = k0 < k1 ? k0 : k1;
    GroupMemoryBarrierWithGroupSync();
}

// one position of the listed block: its key when it is within the limits and lower than best
void bres_eval<let W16 : bool, let PEL : int, let CH : bool, let BK : int, let DCT : int, let C4 : bool>(REF_PARAMS,
    StructuredBuffer<uint4> s4, StructuredBuffer<uint> s1, StructuredBuffer<uint> cs,
    StructuredBuffer<uint> cr, G1Args a, BCtx bc, Lim L, int x0,
    int y0, int vx, int vy, inout uint64_t best, inout uint bsad)
{
    if (!L.ok(vx, vy))
        return;
    // BK 3 (any geometry): the source block from the plane (s4 / s1), not from e_src
    uint sad;
    if (BK == 3 && DCT != 0 && mix_on(a))
        sad = mix_fin(a, lsad_w_mix<W16, PEL>(REF_ARGS, s4, s1, a, a.org + y0 * a.pitch + x0, 0, 1, vx, vy));
    else if (BK == 3)
        sad = luma_fin<DCT>(lsad_w<W16, PEL, DCT>(REF_ARGS, s4, s1, a, a.org + y0 * a.pitch + x0, 0, 1, vx, vy));
    else
        sad = bres_sad<W16, PEL, BK, DCT>(REF_ARGS, a, x0, y0, vx, vy);
    if (CH)
        sad += csad_1<W16, PEL, BK, C4>(cs, cr, a, x0, y0, vx, vy);
    const uint64_t k = cost_key(a, bc, sad, vx, vy);
    if (k < best)
    {
        best = k;
        bsad = sad;
    }
}

// the rescue search of the listed blocks, one group per block at a time; the steps of a block run in order, the
// positions of a step spread over the group. Each block writes only its own vector.
[ForceInline] // the pair kernels call it twice: inlined, no call stack
void bres_body<let W16 : bool, let PEL : int>(uint3 gid, uint3 gtid, G1Args a, StructuredBuffer<uint4> s4,
    StructuredBuffer<uint> s1, REF_PARAMS, RWStructuredBuffer<int> pay)
{
    bres_body_c<W16, PEL, false, 0, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, s1, r1, pay);
}

// CH: with chroma (cs / cr: the source / reference super frame's buffer)
[ForceInline]
void bres_body_c<let W16 : bool, let PEL : int, let CH : bool, let BK : int, let DCT : int, let C4 : bool>(uint3 gid, uint3 gtid, G1Args a_in,
    StructuredBuffer<uint4> s4, StructuredBuffer<uint> s1, REF_PARAMS, StructuredBuffer<uint> cs, StructuredBuffer<uint> cr,
    RWStructuredBuffer<int> pay)
{
    const G1Args a = dw_of<DCT>(fsh_z(a_in, gid), pay);
    const int tid = int(gtid.x);
    const int cnt = pay[a.o_list];
    for (int li = int(gid.x); li < cnt; li += BGRID) // the same trip count in every thread of the group
    {
        const int b = pay[a.o_list + 1 + li];
        const int bx = b % a.nbx, by = b / a.nbx, x0 = bx * a.stp, y0 = by * a.stpV;
        const Lim L = lim_of(a, x0, y0);
        if (tid == 0)
        {
            int gx, gy;
            global_of(a, pay, gx, gy);
            int cx[8], cy[8];
            BCtx c;
            make_cands(a, pay, L, gx, gy, bx, by, cx, cy, c);
            e_ctx[0] = c.px;
            e_ctx[1] = c.py;
            e_ctx[2] = c.nlam;
            e_ctx[3] = c.gx;
            e_ctx[4] = c.gy;
            e_ctx[5] = c.n;
            [ForceUnroll] for (int i = 0; i < 5; i++)
                e_ctx[6 + i] = c.c[i];
        }
        if (BK == 1)
        {
            // the four quadrants: 128 loads of 8 samples, two per thread
            [ForceUnroll] for (int h = 0; h < 2; h++)
            {
                const int i = tid + h * BG, k = i >> 5, u = i & 31;
                const int xq = x0 + 16 * (k & 1), yq = y0 + 16 * (k >> 1);
                const uint4 v = load8<W16>(s4, s1, a.org + (yq + (u >> 1)) * a.pitch + xq + (u & 1) * 8, a.ns);
                e_src[i * 4] = v.x;
                e_src[i * 4 + 1] = v.y;
                e_src[i * 4 + 2] = v.z;
                e_src[i * 4 + 3] = v.w;
            }
        }
        else if (tid < 32)
        {
            const uint4 v = load8<W16>(s4, s1, a.org + (y0 + (tid >> 1)) * a.pitch + x0 + (tid & 1) * 8, a.ns);
            e_src[tid * 4] = v.x;
            e_src[tid * 4 + 1] = v.y;
            e_src[tid * 4 + 2] = v.z;
            e_src[tid * 4 + 3] = v.w;
        }
        GroupMemoryBarrierWithGroupSync();
        const BCtx bc = bres_ctx();
        const int o = a.o_pay + 1 + 3 * b;
        const uint found = uint(pay[o + 2]);
        uint64_t best = cost_key(a, bc, found, pay[o], pay[o + 1]);
        uint bsad = found;
        if (a.brange > 0)
        {
            // UMH: the uneven cross (odd distances below the radius) and the big hexagons (rings 1 .. radius / 4)
            // around zero, then the hexagon walk of the radius from the best; the radius is badrange * pel (vector units)
            const int R = a.brange * a.pel, np = umh_np(R);
            for (int q = tid; q < np; q += BG)
            {
                const int2 o = umh_off(q, R);
                bres_eval<W16, PEL, CH, BK, DCT, C4>(REF_ARGS, s4, s1, cs, cr, a, bc, L, x0, y0, o.x, o.y, best, bsad);
            }
            bres_min(tid, best, bsad);
            if (R > 1)
            {
                int cx = cvx(key_code(best)), cy = cvy(key_code(best));
                const uint64_t k0 = best;
                if (tid < 6)
                    bres_eval<W16, PEL, CH, BK, DCT, C4>(REF_ARGS, s4, s1, cs, cr, a, bc, L, x0, y0, cx + hex_dx(tid), cy + hex_dy(tid), best, bsad);
                bres_min(tid, best, bsad);
                if (best != k0)
                {
                    int dir = hex_dir(cvx(key_code(best)) - cx, cvy(key_code(best)) - cy);
                    for (int i = 1; i < R / 2; i++)
                    {
                        cx = cvx(key_code(best));
                        cy = cvy(key_code(best));
                        const uint64_t k1 = best;
                        if (tid < 3)
                        {
                            const int d = (dir + 5 + tid) % 6;
                            bres_eval<W16, PEL, CH, BK, DCT, C4>(REF_ARGS, s4, s1, cs, cr, a, bc, L, x0, y0, cx + hex_dx(d), cy + hex_dy(d), best, bsad);
                        }
                        bres_min(tid, best, bsad);
                        if (best == k1)
                            break;
                        dir = hex_dir(cvx(key_code(best)) - cx, cvy(key_code(best)) - cy);
                    }
                }
            }
            // the square refine
            if (tid < 8)
            {
                const int q = tid + (tid >= 4 ? 1 : 0);
                const int wx = cvx(key_code(best)), wy = cvy(key_code(best));
                bres_eval<W16, PEL, CH, BK, DCT, C4>(REF_ARGS, s4, s1, cs, cr, a, bc, L, x0, y0, wx + q - (q / 3) * 3 - 1, wy + q / 3 - 1, best, bsad);
            }
            bres_min(tid, best, bsad);
        }
        else
        {
            // expanding exhaustive search around zero, ring by ring, until the SAD is below a quarter of the found one;
            // pel 2 as MAnalyse: rings of radius 1, 3, 5 .. below 2 * -badrange, positions 2 apart along the ring
            const int R = -a.brange * a.pel, sp = a.pel;
            for (int i = 1; i < R; i += sp)
            {
                const int nq = 2 * i / sp; // positions per side (its first corner included)
                for (int q = tid; q < 4 * nq; q += BG)
                {
                    int vx, vy;
                    if (q < nq)
                    {
                        vx = -i + sp * q;
                        vy = -i;
                    }
                    else if (q < 2 * nq)
                    {
                        vx = i;
                        vy = -i + sp * (q - nq);
                    }
                    else if (q < 3 * nq)
                    {
                        vx = i - sp * (q - 2 * nq);
                        vy = i;
                    }
                    else
                    {
                        vx = -i;
                        vy = i - sp * (q - 3 * nq);
                    }
                    bres_eval<W16, PEL, CH, BK, DCT, C4>(REF_ARGS, s4, s1, cs, cr, a, bc, L, x0, y0, vx, vy, best, bsad);
                }
                bres_min(tid, best, bsad);
                if (bsad < found / 4u)
                    break;
            }
        }
        if (PEL == 4)
        {
            // pel 4 as MAnalyse: the rings of radius 1, 2, 3 around the best (a 7 x 7 square without its centre), every
            // thread calls bres_min
            if (tid < 48)
            {
                const int q = tid + (tid >= 24 ? 1 : 0);
                const int wx = cvx(key_code(best)), wy = cvy(key_code(best));
                bres_eval<W16, PEL, CH, BK, DCT, C4>(REF_ARGS, s4, s1, cs, cr, a, bc, L, x0, y0, wx + q - (q / 7) * 7 - 3, wy + q / 7 - 3, best, bsad);
            }
            bres_min(tid, best, bsad);
        }
        if (PEL == 2)
        {
            // pel 2 as MAnalyse: the 8 neighbours of the best (the half-sample ring of radius 1), every thread calls
            // bres_min
            if (tid < 8)
            {
                const int q = tid + (tid >= 4 ? 1 : 0);
                const int wx = cvx(key_code(best)), wy = cvy(key_code(best));
                bres_eval<W16, PEL, CH, BK, DCT, C4>(REF_ARGS, s4, s1, cs, cr, a, bc, L, x0, y0, wx + q - (q / 3) * 3 - 1, wy + q / 3 - 1, best, bsad);
            }
            bres_min(tid, best, bsad);
        }
        if (tid == 0)
            put_vec(a, pay, b, key_code(best), bsad);
        GroupMemoryBarrierWithGroupSync();
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform RWStructuredBuffer<int> pay)
{
    bres_body<false, 1>(gid, gtid, a, s4, s1, REF_ONE, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform RWStructuredBuffer<int> pay)
{
    bres_body<true, 1>(gid, gtid, a, s4, s1, REF_ONE, pay);
}

// the rescue on level 0 of a pel 2 super (vectors in half samples, the reference's four sub-sample planes)
[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform RWStructuredBuffer<int> pay)
{
    bres_body<false, 2>(gid, gtid, a, s4, s1, REF_ARGS, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform RWStructuredBuffer<int> pay)
{
    bres_body<true, 2>(gid, gtid, a, s4, s1, REF_ARGS, pay);
}

// ---- pair batch: both directions of one frame pair in one dispatch ---------------------------------------------------
// The group's z index selects the search: z 0 searches frame A (source) against frame B (reference) into pay, z 1
// searches B against A into pay2. The bodies are the single-search bodies (a group touches only its own search's
// payload buffer), so each payload is bit-identical to a single search. Planes: s4 / s1 frame A's level plane, r4 / r1
// frame B's; pel 2: r4h..r1d B's sub-sample planes, q4h..q1d A's. The choice depends only on z, the same in the whole
// group, so the group barriers of the bodies are reached by every thread of the group.
// CUDA (MVG_SLANG_CUDA, set by the CUDA build): the buffers are device pointers, picked before one call of the body
// (one copy of its code); SPIR-V cannot pick between descriptors at run time, so there each search has its own call.
#define PAIR_PEL1 uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, \
    uniform StructuredBuffer<uint4> r4, uniform StructuredBuffer<uint> r1, uniform RWStructuredBuffer<int> pay, \
    uniform RWStructuredBuffer<int> pay2
#define PAIR_PEL2 uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, \
    uniform StructuredBuffer<uint4> r4, uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, \
    uniform StructuredBuffer<uint> r1h, uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, \
    uniform StructuredBuffer<uint4> r4d, uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, \
    uniform StructuredBuffer<uint> q1h, uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, \
    uniform StructuredBuffer<uint4> q4d, uniform StructuredBuffer<uint> q1d, uniform RWStructuredBuffer<int> pay, \
    uniform RWStructuredBuffer<int> pay2
#define REF_ONE_A s4, s1, s4, s1, s4, s1, s4, s1
#define REF_ARGS_A s4, s1, q4h, q1h, q4v, q1v, q4d, q1d
#ifdef MVG_SLANG_CUDA
// the search's buffers (x...): z 0 as given, z 1 with the frames swapped
#define PAIR_SEL1 const bool z1 = gid.z != 0; \
    StructuredBuffer<uint4> xs4 = z1 ? r4 : s4; StructuredBuffer<uint> xs1 = z1 ? r1 : s1; \
    StructuredBuffer<uint4> xr4 = z1 ? s4 : r4; StructuredBuffer<uint> xr1 = z1 ? s1 : r1; \
    RWStructuredBuffer<int> xp = z1 ? pay2 : pay;
#define PAIR_SEL2 PAIR_SEL1 \
    StructuredBuffer<uint4> xr4h = z1 ? q4h : r4h; StructuredBuffer<uint> xr1h = z1 ? q1h : r1h; \
    StructuredBuffer<uint4> xr4v = z1 ? q4v : r4v; StructuredBuffer<uint> xr1v = z1 ? q1v : r1v; \
    StructuredBuffer<uint4> xr4d = z1 ? q4d : r4d; StructuredBuffer<uint> xr1d = z1 ? q1d : r1d;
#define XREF_ONE xr4, xr1, xr4, xr1, xr4, xr1, xr4, xr1
#define XREF_ARGS xr4, xr1, xr4h, xr1h, xr4v, xr1v, xr4d, xr1d
#endif

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_clear_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1ClrArgs p,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
    const int i = int(gid.x) * 256 + int(gtid.x);
    if (i < p.nzero)
    {
        if (gid.z == 0)
            pay[p.o_zero + i] = 0;
        else
            pay2[p.o_zero + i] = 0;
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a, PAIR_PEL1)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    top_body<false>(gid, gtid, a, xs4, xs1, xr4, xr1, xp);
#else
    if (gid.z == 0)
        top_body<false>(gid, gtid, a, s4, s1, r4, r1, pay);
    else
        top_body<false>(gid, gtid, a, r4, r1, s4, s1, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a, PAIR_PEL1)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    top_body<true>(gid, gtid, a, xs4, xs1, xr4, xr1, xp);
#else
    if (gid.z == 0)
        top_body<true>(gid, gtid, a, s4, s1, r4, r1, pay);
    else
        top_body<true>(gid, gtid, a, r4, r1, s4, s1, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a, PAIR_PEL1)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    plain_body<false, 1>(gid, gtid, a, xs4, xs1, XREF_ONE, xp);
#else
    if (gid.z == 0)
        plain_body<false, 1>(gid, gtid, a, s4, s1, REF_ONE, pay);
    else
        plain_body<false, 1>(gid, gtid, a, r4, r1, REF_ONE_A, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a, PAIR_PEL1)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    plain_body<true, 1>(gid, gtid, a, xs4, xs1, XREF_ONE, xp);
#else
    if (gid.z == 0)
        plain_body<true, 1>(gid, gtid, a, s4, s1, REF_ONE, pay);
    else
        plain_body<true, 1>(gid, gtid, a, r4, r1, REF_ONE_A, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a, PAIR_PEL2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    plain_body<false, 2>(gid, gtid, a, xs4, xs1, XREF_ARGS, xp);
#else
    if (gid.z == 0)
        plain_body<false, 2>(gid, gtid, a, s4, s1, REF_ARGS, pay);
    else
        plain_body<false, 2>(gid, gtid, a, r4, r1, REF_ARGS_A, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a, PAIR_PEL2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    plain_body<true, 2>(gid, gtid, a, xs4, xs1, XREF_ARGS, xp);
#else
    if (gid.z == 0)
        plain_body<true, 2>(gid, gtid, a, s4, s1, REF_ARGS, pay);
    else
        plain_body<true, 2>(gid, gtid, a, r4, r1, REF_ARGS_A, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_cells_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a, PAIR_PEL1)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    cells_body<false, 0>(gid, gtid, a, xs4, xs1, xr4, xr1, xp);
#else
    if (gid.z == 0)
        cells_body<false, 0>(gid, gtid, a, s4, s1, r4, r1, pay);
    else
        cells_body<false, 0>(gid, gtid, a, r4, r1, s4, s1, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_cells_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a, PAIR_PEL1)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    cells_body<true, 0>(gid, gtid, a, xs4, xs1, xr4, xr1, xp);
#else
    if (gid.z == 0)
        cells_body<true, 0>(gid, gtid, a, s4, s1, r4, r1, pay);
    else
        cells_body<true, 0>(gid, gtid, a, r4, r1, s4, s1, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_cells_b2_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a, PAIR_PEL1)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    cells_body<false, 1>(gid, gtid, a, xs4, xs1, xr4, xr1, xp);
#else
    if (gid.z == 0)
        cells_body<false, 1>(gid, gtid, a, s4, s1, r4, r1, pay);
    else
        cells_body<false, 1>(gid, gtid, a, r4, r1, s4, s1, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_cells_b2_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a, PAIR_PEL1)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    cells_body<true, 1>(gid, gtid, a, xs4, xs1, xr4, xr1, xp);
#else
    if (gid.z == 0)
        cells_body<true, 1>(gid, gtid, a, s4, s1, r4, r1, pay);
    else
        cells_body<true, 1>(gid, gtid, a, r4, r1, s4, s1, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_cells_g_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a, PAIR_PEL1)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    cells_body<false, 2>(gid, gtid, a, xs4, xs1, xr4, xr1, xp);
#else
    if (gid.z == 0)
        cells_body<false, 2>(gid, gtid, a, s4, s1, r4, r1, pay);
    else
        cells_body<false, 2>(gid, gtid, a, r4, r1, s4, s1, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_cells_g_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a, PAIR_PEL1)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    cells_body<true, 2>(gid, gtid, a, xs4, xs1, xr4, xr1, xp);
#else
    if (gid.z == 0)
        cells_body<true, 2>(gid, gtid, a, s4, s1, r4, r1, pay);
    else
        cells_body<true, 2>(gid, gtid, a, r4, r1, s4, s1, pay2);
#endif
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void k_g1_bsel_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    RWStructuredBuffer<int> xp = gid.z != 0 ? pay2 : pay;
    bsel_body(gtid, a, xp);
#else
    if (gid.z == 0)
        bsel_body(gtid, a, pay);
    else
        bsel_body(gtid, a, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a, PAIR_PEL1)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    bres_body<false, 1>(gid, gtid, a, xs4, xs1, XREF_ONE, xp);
#else
    if (gid.z == 0)
        bres_body<false, 1>(gid, gtid, a, s4, s1, REF_ONE, pay);
    else
        bres_body<false, 1>(gid, gtid, a, r4, r1, REF_ONE_A, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a, PAIR_PEL1)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    bres_body<true, 1>(gid, gtid, a, xs4, xs1, XREF_ONE, xp);
#else
    if (gid.z == 0)
        bres_body<true, 1>(gid, gtid, a, s4, s1, REF_ONE, pay);
    else
        bres_body<true, 1>(gid, gtid, a, r4, r1, REF_ONE_A, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a, PAIR_PEL2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    bres_body<false, 2>(gid, gtid, a, xs4, xs1, XREF_ARGS, xp);
#else
    if (gid.z == 0)
        bres_body<false, 2>(gid, gtid, a, s4, s1, REF_ARGS, pay);
    else
        bres_body<false, 2>(gid, gtid, a, r4, r1, REF_ARGS_A, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a, PAIR_PEL2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    bres_body<true, 2>(gid, gtid, a, xs4, xs1, XREF_ARGS, xp);
#else
    if (gid.z == 0)
        bres_body<true, 2>(gid, gtid, a, s4, s1, REF_ARGS, pay);
    else
        bres_body<true, 2>(gid, gtid, a, r4, r1, REF_ARGS_A, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a, PAIR_PEL1)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    pgrp_body<false, 8>(gid, gtid, a, xs4, xs1, xr4, xr1, xp);
#else
    if (gid.z == 0)
        pgrp_body<false, 8>(gid, gtid, a, s4, s1, r4, r1, pay);
    else
        pgrp_body<false, 8>(gid, gtid, a, r4, r1, s4, s1, pay2);
#endif
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a, PAIR_PEL1)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    pgrp_body<false, 4>(gid, gtid, a, xs4, xs1, xr4, xr1, xp);
#else
    if (gid.z == 0)
        pgrp_body<false, 4>(gid, gtid, a, s4, s1, r4, r1, pay);
    else
        pgrp_body<false, 4>(gid, gtid, a, r4, r1, s4, s1, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a, PAIR_PEL1)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    pgrp_body<true, 8>(gid, gtid, a, xs4, xs1, xr4, xr1, xp);
#else
    if (gid.z == 0)
        pgrp_body<true, 8>(gid, gtid, a, s4, s1, r4, r1, pay);
    else
        pgrp_body<true, 8>(gid, gtid, a, r4, r1, s4, s1, pay2);
#endif
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a, PAIR_PEL1)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    pgrp_body<true, 4>(gid, gtid, a, xs4, xs1, xr4, xr1, xp);
#else
    if (gid.z == 0)
        pgrp_body<true, 4>(gid, gtid, a, s4, s1, r4, r1, pay);
    else
        pgrp_body<true, 4>(gid, gtid, a, r4, r1, s4, s1, pay2);
#endif
}

// ---- chroma (chroma=true, 4:2:0 / 4:2:2): the same kernels with the chroma SAD added (CH) --------------------------
// Single form: cs / cr the source / reference super frame's whole buffer (the chroma planes at the offsets of G1Args).
// Pair form: ca / cb frame A's / B's super buffer (z 0: A against B, z 1: B against A).

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_c(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<false, true, 0, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_c_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<true, true, 0, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_c_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    top_body_c<false, true, 0, 0, false>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        top_body_c<false, true, 0, 0, false>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        top_body_c<false, true, 0, 0, false>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_c_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    top_body_c<true, true, 0, 0, false>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        top_body_c<true, true, 0, 0, false>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        top_body_c<true, true, 0, 0, false>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_c(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 1, true, 0, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_c_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 1, true, 0, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_c_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    plain_body_c<false, 1, true, 0, 0, false>(gid, gtid, a, xs4, xs1, XREF_ONE, xcs, xcr, xp);
#else
    if (gid.z == 0)
        plain_body_c<false, 1, true, 0, 0, false>(gid, gtid, a, s4, s1, REF_ONE, ca, cb, pay);
    else
        plain_body_c<false, 1, true, 0, 0, false>(gid, gtid, a, r4, r1, REF_ONE_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_c_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    plain_body_c<true, 1, true, 0, 0, false>(gid, gtid, a, xs4, xs1, XREF_ONE, xcs, xcr, xp);
#else
    if (gid.z == 0)
        plain_body_c<true, 1, true, 0, 0, false>(gid, gtid, a, s4, s1, REF_ONE, ca, cb, pay);
    else
        plain_body_c<true, 1, true, 0, 0, false>(gid, gtid, a, r4, r1, REF_ONE_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_c(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 8, true, 0, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_c_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 8, true, 0, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_c_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    pgrp_body_c<false, 8, true, 0, 0, false>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        pgrp_body_c<false, 8, true, 0, 0, false>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        pgrp_body_c<false, 8, true, 0, 0, false>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_c_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    pgrp_body_c<true, 8, true, 0, 0, false>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        pgrp_body_c<true, 8, true, 0, 0, false>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        pgrp_body_c<true, 8, true, 0, 0, false>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_c(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 4, true, 0, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_c_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 4, true, 0, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_c_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    pgrp_body_c<false, 4, true, 0, 0, false>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        pgrp_body_c<false, 4, true, 0, 0, false>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        pgrp_body_c<false, 4, true, 0, 0, false>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_c_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    pgrp_body_c<true, 4, true, 0, 0, false>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        pgrp_body_c<true, 4, true, 0, 0, false>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        pgrp_body_c<true, 4, true, 0, 0, false>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_c(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 2, true, 0, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_c_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 2, true, 0, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_c_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    plain_body_c<false, 2, true, 0, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        plain_body_c<false, 2, true, 0, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        plain_body_c<false, 2, true, 0, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_c_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    plain_body_c<true, 2, true, 0, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        plain_body_c<true, 2, true, 0, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        plain_body_c<true, 2, true, 0, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_cells_c(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    cells_body_c<false, 0, true, 0>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_cells_c_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    cells_body_c<true, 0, true, 0>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_cells_c_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    cells_body_c<false, 0, true, 0>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        cells_body_c<false, 0, true, 0>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        cells_body_c<false, 0, true, 0>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_cells_c_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    cells_body_c<true, 0, true, 0>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        cells_body_c<true, 0, true, 0>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        cells_body_c<true, 0, true, 0>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_cells_b2_c(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    cells_body_c<false, 1, true, 0>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_cells_b2_c_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    cells_body_c<true, 1, true, 0>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_cells_b2_c_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    cells_body_c<false, 1, true, 0>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        cells_body_c<false, 1, true, 0>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        cells_body_c<false, 1, true, 0>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_cells_b2_c_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    cells_body_c<true, 1, true, 0>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        cells_body_c<true, 1, true, 0>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        cells_body_c<true, 1, true, 0>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_cells_g_c(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    cells_body_c<false, 2, true, 0>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_cells_g_c_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    cells_body_c<true, 2, true, 0>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_cells_g_c_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    cells_body_c<false, 2, true, 0>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        cells_body_c<false, 2, true, 0>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        cells_body_c<false, 2, true, 0>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_cells_g_c_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    cells_body_c<true, 2, true, 0>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        cells_body_c<true, 2, true, 0>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        cells_body_c<true, 2, true, 0>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_c(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 1, true, 0, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_c_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 1, true, 0, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_c_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    bres_body_c<false, 1, true, 0, 0, false>(gid, gtid, a, xs4, xs1, XREF_ONE, xcs, xcr, xp);
#else
    if (gid.z == 0)
        bres_body_c<false, 1, true, 0, 0, false>(gid, gtid, a, s4, s1, REF_ONE, ca, cb, pay);
    else
        bres_body_c<false, 1, true, 0, 0, false>(gid, gtid, a, r4, r1, REF_ONE_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_c_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    bres_body_c<true, 1, true, 0, 0, false>(gid, gtid, a, xs4, xs1, XREF_ONE, xcs, xcr, xp);
#else
    if (gid.z == 0)
        bres_body_c<true, 1, true, 0, 0, false>(gid, gtid, a, s4, s1, REF_ONE, ca, cb, pay);
    else
        bres_body_c<true, 1, true, 0, 0, false>(gid, gtid, a, r4, r1, REF_ONE_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_c(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 2, true, 0, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_c_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 2, true, 0, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_c_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    bres_body_c<false, 2, true, 0, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        bres_body_c<false, 2, true, 0, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        bres_body_c<false, 2, true, 0, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_c_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    bres_body_c<true, 2, true, 0, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        bres_body_c<true, 2, true, 0, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        bres_body_c<true, 2, true, 0, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

// ---- 32x32 blocks (B32): the one-wave-per-block kernels with four 16x16 quadrants per block ----------------------
// _b luma, _bc luma + chroma; both with the parameters of the chroma kernels (cs / cr, ca / cb: unused by _b).

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_b(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<false, false, 1, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_b_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<true, false, 1, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_b_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    top_body_c<false, false, 1, 0, false>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        top_body_c<false, false, 1, 0, false>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        top_body_c<false, false, 1, 0, false>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_b_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    top_body_c<true, false, 1, 0, false>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        top_body_c<true, false, 1, 0, false>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        top_body_c<true, false, 1, 0, false>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_b(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 1, false, 1, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_b_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 1, false, 1, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_b_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    plain_body_c<false, 1, false, 1, 0, false>(gid, gtid, a, xs4, xs1, XREF_ONE, xcs, xcr, xp);
#else
    if (gid.z == 0)
        plain_body_c<false, 1, false, 1, 0, false>(gid, gtid, a, s4, s1, REF_ONE, ca, cb, pay);
    else
        plain_body_c<false, 1, false, 1, 0, false>(gid, gtid, a, r4, r1, REF_ONE_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_b_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    plain_body_c<true, 1, false, 1, 0, false>(gid, gtid, a, xs4, xs1, XREF_ONE, xcs, xcr, xp);
#else
    if (gid.z == 0)
        plain_body_c<true, 1, false, 1, 0, false>(gid, gtid, a, s4, s1, REF_ONE, ca, cb, pay);
    else
        plain_body_c<true, 1, false, 1, 0, false>(gid, gtid, a, r4, r1, REF_ONE_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_b(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 8, false, 1, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_b_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 8, false, 1, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_b_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    pgrp_body_c<false, 8, false, 1, 0, false>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        pgrp_body_c<false, 8, false, 1, 0, false>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        pgrp_body_c<false, 8, false, 1, 0, false>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_b_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    pgrp_body_c<true, 8, false, 1, 0, false>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        pgrp_body_c<true, 8, false, 1, 0, false>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        pgrp_body_c<true, 8, false, 1, 0, false>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_b(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 4, false, 1, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_b_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 4, false, 1, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_b_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    pgrp_body_c<false, 4, false, 1, 0, false>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        pgrp_body_c<false, 4, false, 1, 0, false>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        pgrp_body_c<false, 4, false, 1, 0, false>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_b_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    pgrp_body_c<true, 4, false, 1, 0, false>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        pgrp_body_c<true, 4, false, 1, 0, false>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        pgrp_body_c<true, 4, false, 1, 0, false>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_b(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 2, false, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_b_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 2, false, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_b_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    plain_body_c<false, 2, false, 1, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        plain_body_c<false, 2, false, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        plain_body_c<false, 2, false, 1, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_b_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    plain_body_c<true, 2, false, 1, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        plain_body_c<true, 2, false, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        plain_body_c<true, 2, false, 1, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_b(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 1, false, 1, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_b_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 1, false, 1, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_b_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    bres_body_c<false, 1, false, 1, 0, false>(gid, gtid, a, xs4, xs1, XREF_ONE, xcs, xcr, xp);
#else
    if (gid.z == 0)
        bres_body_c<false, 1, false, 1, 0, false>(gid, gtid, a, s4, s1, REF_ONE, ca, cb, pay);
    else
        bres_body_c<false, 1, false, 1, 0, false>(gid, gtid, a, r4, r1, REF_ONE_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_b_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    bres_body_c<true, 1, false, 1, 0, false>(gid, gtid, a, xs4, xs1, XREF_ONE, xcs, xcr, xp);
#else
    if (gid.z == 0)
        bres_body_c<true, 1, false, 1, 0, false>(gid, gtid, a, s4, s1, REF_ONE, ca, cb, pay);
    else
        bres_body_c<true, 1, false, 1, 0, false>(gid, gtid, a, r4, r1, REF_ONE_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_b(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 2, false, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_b_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 2, false, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_b_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    bres_body_c<false, 2, false, 1, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        bres_body_c<false, 2, false, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        bres_body_c<false, 2, false, 1, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_b_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    bres_body_c<true, 2, false, 1, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        bres_body_c<true, 2, false, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        bres_body_c<true, 2, false, 1, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_bc(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<false, true, 1, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_bc_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<true, true, 1, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_bc_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    top_body_c<false, true, 1, 0, false>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        top_body_c<false, true, 1, 0, false>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        top_body_c<false, true, 1, 0, false>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_bc_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    top_body_c<true, true, 1, 0, false>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        top_body_c<true, true, 1, 0, false>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        top_body_c<true, true, 1, 0, false>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_bc(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 1, true, 1, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_bc_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 1, true, 1, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_bc_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    plain_body_c<false, 1, true, 1, 0, false>(gid, gtid, a, xs4, xs1, XREF_ONE, xcs, xcr, xp);
#else
    if (gid.z == 0)
        plain_body_c<false, 1, true, 1, 0, false>(gid, gtid, a, s4, s1, REF_ONE, ca, cb, pay);
    else
        plain_body_c<false, 1, true, 1, 0, false>(gid, gtid, a, r4, r1, REF_ONE_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_bc_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    plain_body_c<true, 1, true, 1, 0, false>(gid, gtid, a, xs4, xs1, XREF_ONE, xcs, xcr, xp);
#else
    if (gid.z == 0)
        plain_body_c<true, 1, true, 1, 0, false>(gid, gtid, a, s4, s1, REF_ONE, ca, cb, pay);
    else
        plain_body_c<true, 1, true, 1, 0, false>(gid, gtid, a, r4, r1, REF_ONE_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_bc(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 8, true, 1, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_bc_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 8, true, 1, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_bc_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    pgrp_body_c<false, 8, true, 1, 0, false>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        pgrp_body_c<false, 8, true, 1, 0, false>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        pgrp_body_c<false, 8, true, 1, 0, false>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_bc_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    pgrp_body_c<true, 8, true, 1, 0, false>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        pgrp_body_c<true, 8, true, 1, 0, false>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        pgrp_body_c<true, 8, true, 1, 0, false>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_bc(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 4, true, 1, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_bc_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 4, true, 1, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_bc_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    pgrp_body_c<false, 4, true, 1, 0, false>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        pgrp_body_c<false, 4, true, 1, 0, false>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        pgrp_body_c<false, 4, true, 1, 0, false>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_bc_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    pgrp_body_c<true, 4, true, 1, 0, false>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        pgrp_body_c<true, 4, true, 1, 0, false>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        pgrp_body_c<true, 4, true, 1, 0, false>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_bc(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 2, true, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_bc_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 2, true, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_bc_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    plain_body_c<false, 2, true, 1, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        plain_body_c<false, 2, true, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        plain_body_c<false, 2, true, 1, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_bc_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    plain_body_c<true, 2, true, 1, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        plain_body_c<true, 2, true, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        plain_body_c<true, 2, true, 1, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_bc(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 1, true, 1, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_bc_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 1, true, 1, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_bc_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    bres_body_c<false, 1, true, 1, 0, false>(gid, gtid, a, xs4, xs1, XREF_ONE, xcs, xcr, xp);
#else
    if (gid.z == 0)
        bres_body_c<false, 1, true, 1, 0, false>(gid, gtid, a, s4, s1, REF_ONE, ca, cb, pay);
    else
        bres_body_c<false, 1, true, 1, 0, false>(gid, gtid, a, r4, r1, REF_ONE_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_bc_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    bres_body_c<true, 1, true, 1, 0, false>(gid, gtid, a, xs4, xs1, XREF_ONE, xcs, xcr, xp);
#else
    if (gid.z == 0)
        bres_body_c<true, 1, true, 1, 0, false>(gid, gtid, a, s4, s1, REF_ONE, ca, cb, pay);
    else
        bres_body_c<true, 1, true, 1, 0, false>(gid, gtid, a, r4, r1, REF_ONE_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_bc(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 2, true, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_bc_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 2, true, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_bc_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    bres_body_c<false, 2, true, 1, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        bres_body_c<false, 2, true, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        bres_body_c<false, 2, true, 1, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_bc_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    bres_body_c<true, 2, true, 1, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        bres_body_c<true, 2, true, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        bres_body_c<true, 2, true, 1, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

// ---- 8x8 blocks (BK 2): the one-wave-per-block kernels, four positions per wave at a time (lane groups of 8) -----
// _e luma, _ec luma + chroma; both with the parameters of the chroma kernels (cs / cr, ca / cb: unused by _e).

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_e(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<false, false, 2, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_e_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<true, false, 2, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_e_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    top_body_c<false, false, 2, 0, false>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        top_body_c<false, false, 2, 0, false>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        top_body_c<false, false, 2, 0, false>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_e_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    top_body_c<true, false, 2, 0, false>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        top_body_c<true, false, 2, 0, false>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        top_body_c<true, false, 2, 0, false>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_e(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 1, false, 2, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_e_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 1, false, 2, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_e_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    plain_body_c<false, 1, false, 2, 0, false>(gid, gtid, a, xs4, xs1, XREF_ONE, xcs, xcr, xp);
#else
    if (gid.z == 0)
        plain_body_c<false, 1, false, 2, 0, false>(gid, gtid, a, s4, s1, REF_ONE, ca, cb, pay);
    else
        plain_body_c<false, 1, false, 2, 0, false>(gid, gtid, a, r4, r1, REF_ONE_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_e_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    plain_body_c<true, 1, false, 2, 0, false>(gid, gtid, a, xs4, xs1, XREF_ONE, xcs, xcr, xp);
#else
    if (gid.z == 0)
        plain_body_c<true, 1, false, 2, 0, false>(gid, gtid, a, s4, s1, REF_ONE, ca, cb, pay);
    else
        plain_body_c<true, 1, false, 2, 0, false>(gid, gtid, a, r4, r1, REF_ONE_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_e(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 8, false, 2, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_e_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 8, false, 2, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_e_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    pgrp_body_c<false, 8, false, 2, 0, false>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        pgrp_body_c<false, 8, false, 2, 0, false>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        pgrp_body_c<false, 8, false, 2, 0, false>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_e_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    pgrp_body_c<true, 8, false, 2, 0, false>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        pgrp_body_c<true, 8, false, 2, 0, false>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        pgrp_body_c<true, 8, false, 2, 0, false>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_e(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 4, false, 2, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_e_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 4, false, 2, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_e_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    pgrp_body_c<false, 4, false, 2, 0, false>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        pgrp_body_c<false, 4, false, 2, 0, false>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        pgrp_body_c<false, 4, false, 2, 0, false>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_e_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    pgrp_body_c<true, 4, false, 2, 0, false>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        pgrp_body_c<true, 4, false, 2, 0, false>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        pgrp_body_c<true, 4, false, 2, 0, false>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_e(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 2, false, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_e_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 2, false, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_e_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    plain_body_c<false, 2, false, 2, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        plain_body_c<false, 2, false, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        plain_body_c<false, 2, false, 2, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_e_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    plain_body_c<true, 2, false, 2, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        plain_body_c<true, 2, false, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        plain_body_c<true, 2, false, 2, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_e(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 1, false, 2, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_e_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 1, false, 2, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_e_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    bres_body_c<false, 1, false, 2, 0, false>(gid, gtid, a, xs4, xs1, XREF_ONE, xcs, xcr, xp);
#else
    if (gid.z == 0)
        bres_body_c<false, 1, false, 2, 0, false>(gid, gtid, a, s4, s1, REF_ONE, ca, cb, pay);
    else
        bres_body_c<false, 1, false, 2, 0, false>(gid, gtid, a, r4, r1, REF_ONE_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_e_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    bres_body_c<true, 1, false, 2, 0, false>(gid, gtid, a, xs4, xs1, XREF_ONE, xcs, xcr, xp);
#else
    if (gid.z == 0)
        bres_body_c<true, 1, false, 2, 0, false>(gid, gtid, a, s4, s1, REF_ONE, ca, cb, pay);
    else
        bres_body_c<true, 1, false, 2, 0, false>(gid, gtid, a, r4, r1, REF_ONE_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_e(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 2, false, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_e_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 2, false, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_e_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    bres_body_c<false, 2, false, 2, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        bres_body_c<false, 2, false, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        bres_body_c<false, 2, false, 2, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_e_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    bres_body_c<true, 2, false, 2, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        bres_body_c<true, 2, false, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        bres_body_c<true, 2, false, 2, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_ec(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<false, true, 2, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_ec_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<true, true, 2, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_ec_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    top_body_c<false, true, 2, 0, false>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        top_body_c<false, true, 2, 0, false>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        top_body_c<false, true, 2, 0, false>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_ec_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    top_body_c<true, true, 2, 0, false>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        top_body_c<true, true, 2, 0, false>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        top_body_c<true, true, 2, 0, false>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_ec(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 1, true, 2, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_ec_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 1, true, 2, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_ec_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    plain_body_c<false, 1, true, 2, 0, false>(gid, gtid, a, xs4, xs1, XREF_ONE, xcs, xcr, xp);
#else
    if (gid.z == 0)
        plain_body_c<false, 1, true, 2, 0, false>(gid, gtid, a, s4, s1, REF_ONE, ca, cb, pay);
    else
        plain_body_c<false, 1, true, 2, 0, false>(gid, gtid, a, r4, r1, REF_ONE_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_ec_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    plain_body_c<true, 1, true, 2, 0, false>(gid, gtid, a, xs4, xs1, XREF_ONE, xcs, xcr, xp);
#else
    if (gid.z == 0)
        plain_body_c<true, 1, true, 2, 0, false>(gid, gtid, a, s4, s1, REF_ONE, ca, cb, pay);
    else
        plain_body_c<true, 1, true, 2, 0, false>(gid, gtid, a, r4, r1, REF_ONE_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_ec(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 8, true, 2, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_ec_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 8, true, 2, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_ec_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    pgrp_body_c<false, 8, true, 2, 0, false>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        pgrp_body_c<false, 8, true, 2, 0, false>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        pgrp_body_c<false, 8, true, 2, 0, false>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_ec_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    pgrp_body_c<true, 8, true, 2, 0, false>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        pgrp_body_c<true, 8, true, 2, 0, false>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        pgrp_body_c<true, 8, true, 2, 0, false>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_ec(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 4, true, 2, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_ec_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 4, true, 2, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_ec_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    pgrp_body_c<false, 4, true, 2, 0, false>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        pgrp_body_c<false, 4, true, 2, 0, false>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        pgrp_body_c<false, 4, true, 2, 0, false>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_ec_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    pgrp_body_c<true, 4, true, 2, 0, false>(gid, gtid, a, xs4, xs1, xr4, xr1, xcs, xcr, xp);
#else
    if (gid.z == 0)
        pgrp_body_c<true, 4, true, 2, 0, false>(gid, gtid, a, s4, s1, r4, r1, ca, cb, pay);
    else
        pgrp_body_c<true, 4, true, 2, 0, false>(gid, gtid, a, r4, r1, s4, s1, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_ec(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 2, true, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_ec_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 2, true, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_ec_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    plain_body_c<false, 2, true, 2, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        plain_body_c<false, 2, true, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        plain_body_c<false, 2, true, 2, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_ec_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    plain_body_c<true, 2, true, 2, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        plain_body_c<true, 2, true, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        plain_body_c<true, 2, true, 2, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_ec(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 1, true, 2, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_ec_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 1, true, 2, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_ec_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    bres_body_c<false, 1, true, 2, 0, false>(gid, gtid, a, xs4, xs1, XREF_ONE, xcs, xcr, xp);
#else
    if (gid.z == 0)
        bres_body_c<false, 1, true, 2, 0, false>(gid, gtid, a, s4, s1, REF_ONE, ca, cb, pay);
    else
        bres_body_c<false, 1, true, 2, 0, false>(gid, gtid, a, r4, r1, REF_ONE_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_ec_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL1
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    bres_body_c<true, 1, true, 2, 0, false>(gid, gtid, a, xs4, xs1, XREF_ONE, xcs, xcr, xp);
#else
    if (gid.z == 0)
        bres_body_c<true, 1, true, 2, 0, false>(gid, gtid, a, s4, s1, REF_ONE, ca, cb, pay);
    else
        bres_body_c<true, 1, true, 2, 0, false>(gid, gtid, a, r4, r1, REF_ONE_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_ec(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 2, true, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_ec_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 2, true, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_ec_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    bres_body_c<false, 2, true, 2, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        bres_body_c<false, 2, true, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        bres_body_c<false, 2, true, 2, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_ec_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    bres_body_c<true, 2, true, 2, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        bres_body_c<true, 2, true, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        bres_body_c<true, 2, true, 2, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

// ---- pel 4: level 0 (k_g1_plain_p4*) and the rescue (k_g1_bres_p4*) of a pel 4 super, as the pel 2 kernels with
// vectors in quarter samples; the reference's 16 sub-sample planes are read from the whole super frame buffer bound as
// r1h (pair: q1h frame A's), the other sub-plane parameters are unused

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform RWStructuredBuffer<int> pay)
{
    plain_body<false, 4>(gid, gtid, a, s4, s1, REF_ARGS, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform RWStructuredBuffer<int> pay)
{
    plain_body<true, 4>(gid, gtid, a, s4, s1, REF_ARGS, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform RWStructuredBuffer<int> pay)
{
    bres_body<false, 4>(gid, gtid, a, s4, s1, REF_ARGS, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform RWStructuredBuffer<int> pay)
{
    bres_body<true, 4>(gid, gtid, a, s4, s1, REF_ARGS, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a, PAIR_PEL2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    plain_body<false, 4>(gid, gtid, a, xs4, xs1, XREF_ARGS, xp);
#else
    if (gid.z == 0)
        plain_body<false, 4>(gid, gtid, a, s4, s1, REF_ARGS, pay);
    else
        plain_body<false, 4>(gid, gtid, a, r4, r1, REF_ARGS_A, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a, PAIR_PEL2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    plain_body<true, 4>(gid, gtid, a, xs4, xs1, XREF_ARGS, xp);
#else
    if (gid.z == 0)
        plain_body<true, 4>(gid, gtid, a, s4, s1, REF_ARGS, pay);
    else
        plain_body<true, 4>(gid, gtid, a, r4, r1, REF_ARGS_A, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a, PAIR_PEL2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    bres_body<false, 4>(gid, gtid, a, xs4, xs1, XREF_ARGS, xp);
#else
    if (gid.z == 0)
        bres_body<false, 4>(gid, gtid, a, s4, s1, REF_ARGS, pay);
    else
        bres_body<false, 4>(gid, gtid, a, r4, r1, REF_ARGS_A, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a, PAIR_PEL2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    bres_body<true, 4>(gid, gtid, a, xs4, xs1, XREF_ARGS, xp);
#else
    if (gid.z == 0)
        bres_body<true, 4>(gid, gtid, a, s4, s1, REF_ARGS, pay);
    else
        bres_body<true, 4>(gid, gtid, a, r4, r1, REF_ARGS_A, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_c(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 4, true, 0, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_c_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 4, true, 0, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_c_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    plain_body_c<false, 4, true, 0, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        plain_body_c<false, 4, true, 0, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        plain_body_c<false, 4, true, 0, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_c_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    plain_body_c<true, 4, true, 0, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        plain_body_c<true, 4, true, 0, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        plain_body_c<true, 4, true, 0, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_c(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 4, true, 0, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_c_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 4, true, 0, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_c_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    bres_body_c<false, 4, true, 0, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        bres_body_c<false, 4, true, 0, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        bres_body_c<false, 4, true, 0, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_c_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    bres_body_c<true, 4, true, 0, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        bres_body_c<true, 4, true, 0, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        bres_body_c<true, 4, true, 0, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_b(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 4, false, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_b_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 4, false, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_b_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    plain_body_c<false, 4, false, 1, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        plain_body_c<false, 4, false, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        plain_body_c<false, 4, false, 1, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_b_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    plain_body_c<true, 4, false, 1, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        plain_body_c<true, 4, false, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        plain_body_c<true, 4, false, 1, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_b(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 4, false, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_b_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 4, false, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_b_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    bres_body_c<false, 4, false, 1, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        bres_body_c<false, 4, false, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        bres_body_c<false, 4, false, 1, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_b_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    bres_body_c<true, 4, false, 1, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        bres_body_c<true, 4, false, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        bres_body_c<true, 4, false, 1, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_bc(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 4, true, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_bc_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 4, true, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_bc_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    plain_body_c<false, 4, true, 1, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        plain_body_c<false, 4, true, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        plain_body_c<false, 4, true, 1, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_bc_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    plain_body_c<true, 4, true, 1, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        plain_body_c<true, 4, true, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        plain_body_c<true, 4, true, 1, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_bc(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 4, true, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_bc_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 4, true, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_bc_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    bres_body_c<false, 4, true, 1, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        bres_body_c<false, 4, true, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        bres_body_c<false, 4, true, 1, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_bc_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    bres_body_c<true, 4, true, 1, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        bres_body_c<true, 4, true, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        bres_body_c<true, 4, true, 1, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_e(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 4, false, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_e_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 4, false, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_e_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    plain_body_c<false, 4, false, 2, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        plain_body_c<false, 4, false, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        plain_body_c<false, 4, false, 2, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_e_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    plain_body_c<true, 4, false, 2, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        plain_body_c<true, 4, false, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        plain_body_c<true, 4, false, 2, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_e(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 4, false, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_e_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 4, false, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_e_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    bres_body_c<false, 4, false, 2, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        bres_body_c<false, 4, false, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        bres_body_c<false, 4, false, 2, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_e_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    bres_body_c<true, 4, false, 2, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        bres_body_c<true, 4, false, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        bres_body_c<true, 4, false, 2, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_ec(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 4, true, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_ec_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 4, true, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_ec_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    plain_body_c<false, 4, true, 2, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        plain_body_c<false, 4, true, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        plain_body_c<false, 4, true, 2, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_ec_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    plain_body_c<true, 4, true, 2, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        plain_body_c<true, 4, true, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        plain_body_c<true, 4, true, 2, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_ec(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 4, true, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_ec_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 4, true, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_ec_x2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    bres_body_c<false, 4, true, 2, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        bres_body_c<false, 4, true, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        bres_body_c<false, 4, true, 2, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_ec_x2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h,
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d,
    uniform StructuredBuffer<uint> q1d, uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2)
{
#ifdef MVG_SLANG_CUDA
    PAIR_SEL2
    StructuredBuffer<uint> xcs = z1 ? cb : ca;
    StructuredBuffer<uint> xcr = z1 ? ca : cb;
    bres_body_c<true, 4, true, 2, 0, false>(gid, gtid, a, xs4, xs1, XREF_ARGS, xcs, xcr, xp);
#else
    if (gid.z == 0)
        bres_body_c<true, 4, true, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, ca, cb, pay);
    else
        bres_body_c<true, 4, true, 2, 0, false>(gid, gtid, a, r4, r1, REF_ARGS_A, cb, ca, pay2);
#endif
}

// ---- SATD (dct 5): the one-wave-per-block kernels with DCT 1, single searches (suffix _d after the block layout's) ----
// all with the chroma parameters cs / cr (unused without chroma)

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<false, false, 0, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<true, false, 0, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_c_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<false, true, 0, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_c_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<true, true, 0, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_b_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<false, false, 1, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_b_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<true, false, 1, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_bc_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<false, true, 1, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_bc_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<true, true, 1, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_e_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<false, false, 2, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_e_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<true, false, 2, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_ec_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<false, true, 2, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_ec_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<true, true, 2, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 1, false, 0, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 1, false, 0, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_c_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 1, true, 0, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_c_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 1, true, 0, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_b_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 1, false, 1, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_b_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 1, false, 1, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_bc_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 1, true, 1, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_bc_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 1, true, 1, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_e_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 1, false, 2, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_e_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 1, false, 2, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_ec_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 1, true, 2, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_ec_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 1, true, 2, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 8, false, 0, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 8, false, 0, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_c_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 8, true, 0, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_c_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 8, true, 0, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_b_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 8, false, 1, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_b_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 8, false, 1, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_bc_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 8, true, 1, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_bc_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 8, true, 1, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_e_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 8, false, 2, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_e_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 8, false, 2, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_ec_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 8, true, 2, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_ec_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 8, true, 2, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 4, false, 0, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 4, false, 0, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_c_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 4, true, 0, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_c_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 4, true, 0, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_b_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 4, false, 1, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_b_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 4, false, 1, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_bc_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 4, true, 1, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_bc_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 4, true, 1, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_e_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 4, false, 2, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_e_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 4, false, 2, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_ec_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 4, true, 2, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_ec_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 4, true, 2, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 2, false, 0, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 2, false, 0, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_c_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 2, true, 0, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_c_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 2, true, 0, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_b_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 2, false, 1, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_b_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 2, false, 1, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_bc_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 2, true, 1, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_bc_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 2, true, 1, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_e_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 2, false, 2, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_e_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 2, false, 2, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_ec_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 2, true, 2, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_ec_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 2, true, 2, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 4, false, 0, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 4, false, 0, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_c_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 4, true, 0, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_c_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 4, true, 0, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_b_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 4, false, 1, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_b_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 4, false, 1, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_bc_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 4, true, 1, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_bc_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 4, true, 1, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_e_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 4, false, 2, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_e_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 4, false, 2, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_ec_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 4, true, 2, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_ec_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 4, true, 2, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 1, false, 0, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 1, false, 0, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_c_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 1, true, 0, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_c_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 1, true, 0, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_b_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 1, false, 1, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_b_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 1, false, 1, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_bc_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 1, true, 1, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_bc_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 1, true, 1, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_e_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 1, false, 2, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_e_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 1, false, 2, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_ec_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 1, true, 2, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_ec_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 1, true, 2, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 2, false, 0, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 2, false, 0, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_c_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 2, true, 0, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_c_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 2, true, 0, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_b_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 2, false, 1, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_b_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 2, false, 1, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_bc_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 2, true, 1, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_bc_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 2, true, 1, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_e_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 2, false, 2, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_e_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 2, false, 2, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_ec_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 2, true, 2, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_ec_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 2, true, 2, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 4, false, 0, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 4, false, 0, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_c_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 4, true, 0, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_c_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 4, true, 0, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_b_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 4, false, 1, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_b_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 4, false, 1, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_bc_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 4, true, 1, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_bc_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 4, true, 1, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_e_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 4, false, 2, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_e_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 4, false, 2, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_ec_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 4, true, 2, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_ec_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 4, true, 2, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

// ---- 4:4:4 chroma (C4): the one-wave-per-block kernels with chroma rows as wide as the luma rows, single searches
// (suffix _c4 / _bc4 / _ec4 by block layout, then _d for SATD) ----

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_c4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<false, true, 0, 0, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_c4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<true, true, 0, 0, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_c4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<false, true, 0, 1, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_c4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<true, true, 0, 1, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_bc4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<false, true, 1, 0, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_bc4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<true, true, 1, 0, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_bc4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<false, true, 1, 1, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_bc4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<true, true, 1, 1, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_ec4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<false, true, 2, 0, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_ec4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<true, true, 2, 0, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_ec4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<false, true, 2, 1, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_ec4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<true, true, 2, 1, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_c4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 1, true, 0, 0, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_c4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 1, true, 0, 0, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_c4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 1, true, 0, 1, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_c4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 1, true, 0, 1, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_bc4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 1, true, 1, 0, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_bc4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 1, true, 1, 0, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_bc4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 1, true, 1, 1, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_bc4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 1, true, 1, 1, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_ec4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 1, true, 2, 0, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_ec4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 1, true, 2, 0, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_ec4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 1, true, 2, 1, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_ec4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 1, true, 2, 1, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_c4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 8, true, 0, 0, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_c4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 8, true, 0, 0, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_c4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 8, true, 0, 1, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_c4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 8, true, 0, 1, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_bc4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 8, true, 1, 0, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_bc4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 8, true, 1, 0, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_bc4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 8, true, 1, 1, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_bc4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 8, true, 1, 1, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_ec4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 8, true, 2, 0, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_ec4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 8, true, 2, 0, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_ec4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 8, true, 2, 1, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_ec4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 8, true, 2, 1, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_c4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 4, true, 0, 0, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_c4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 4, true, 0, 0, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_c4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 4, true, 0, 1, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_c4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 4, true, 0, 1, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_bc4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 4, true, 1, 0, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_bc4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 4, true, 1, 0, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_bc4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 4, true, 1, 1, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_bc4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 4, true, 1, 1, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_ec4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 4, true, 2, 0, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_ec4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 4, true, 2, 0, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_ec4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 4, true, 2, 1, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_ec4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 4, true, 2, 1, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_c4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 2, true, 0, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_c4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 2, true, 0, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_c4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 2, true, 0, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_c4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 2, true, 0, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_bc4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 2, true, 1, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_bc4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 2, true, 1, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_bc4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 2, true, 1, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_bc4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 2, true, 1, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_ec4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 2, true, 2, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_ec4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 2, true, 2, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_ec4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 2, true, 2, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_ec4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 2, true, 2, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_c4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 4, true, 0, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_c4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 4, true, 0, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_c4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 4, true, 0, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_c4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 4, true, 0, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_bc4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 4, true, 1, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_bc4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 4, true, 1, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_bc4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 4, true, 1, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_bc4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 4, true, 1, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_ec4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 4, true, 2, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_ec4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 4, true, 2, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_ec4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 4, true, 2, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_ec4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 4, true, 2, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_c4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 1, true, 0, 0, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_c4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 1, true, 0, 0, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_c4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 1, true, 0, 1, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_c4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 1, true, 0, 1, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_bc4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 1, true, 1, 0, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_bc4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 1, true, 1, 0, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_bc4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 1, true, 1, 1, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_bc4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 1, true, 1, 1, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_ec4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 1, true, 2, 0, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_ec4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 1, true, 2, 0, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_ec4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 1, true, 2, 1, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_ec4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 1, true, 2, 1, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_c4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 2, true, 0, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_c4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 2, true, 0, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_c4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 2, true, 0, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_c4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 2, true, 0, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_bc4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 2, true, 1, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_bc4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 2, true, 1, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_bc4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 2, true, 1, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_bc4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 2, true, 1, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_ec4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 2, true, 2, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_ec4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 2, true, 2, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_ec4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 2, true, 2, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_ec4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 2, true, 2, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_c4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 4, true, 0, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_c4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 4, true, 0, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_c4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 4, true, 0, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_c4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 4, true, 0, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_bc4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 4, true, 1, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_bc4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 4, true, 1, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_bc4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 4, true, 1, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_bc4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 4, true, 1, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_ec4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 4, true, 2, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_ec4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 4, true, 2, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_ec4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 4, true, 2, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_ec4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 4, true, 2, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

// ---- coarsest level, neighbour passes: one wave per block, 8 blocks per group ---------------------------------------
// When the levels parameter leaves out the pyramid's coarsest levels, the coarsest level searched has many blocks, and
// its search around zero (k_g1_top) misses motion beyond the search's reach. A search in scan order (each block starting
// from the vectors of the blocks searched before it) carries a found vector on from block to block, but it is
// sequential. Here k_g1_top runs first, then a fixed number of passes of k_g1_nbr: every block of a pass takes the
// vectors of the pass before (a.o_cpay: that pass's size word, the same block grid) as its neighbours' vectors,
// measures them and searches around the best, so a vector travels one block (and the search's reach) per pass. All
// blocks of a pass are independent: the result does not depend on the order the blocks run in.
// The candidates of block (bx, by) and its cost rules: the scan-order predictors (the side neighbour searched before it
// in its row: the left one, with meander on odd rows the right one; the upper one and the upper one on the other side;
// each the zero vector with SAD 0 where missing), their median as the predictor (the first row: the side one), the
// largest of their SADs fading the lambda (the first row: no lambda term); then the block's own vector, the other side's
// and the lower neighbour's vectors (new vectors) and zero.
int nbr_cands(G1Args a, RWStructuredBuffer<int> pay, Lim L, int bx, int by, inout int ox[8], inout int oy[8],
    out BCtx bc)
{
    const int dir = (a.meander != 0 && (by & 1) != 0) ? -1 : 1; // the row's scan direction
    const int o = a.o_cpay + 1 + 3 * (by * a.nbx + bx);
    const int sx = bx - dir, dx = bx + dir; // the side searched before in a scan, the other side
    int lx = 0, ly = a.fsh, ux = 0, uy = a.fsh, rx = 0, ry = a.fsh;
    uint sl = 0, su = 0, sr = 0;
    if (sx >= 0 && sx < a.nbx)
    {
        const int q = o - 3 * dir;
        lx = pay[q];
        ly = pay[q + 1];
        sl = uint(pay[q + 2]);
    }
    if (by > 0)
    {
        const int q = o - 3 * a.nbx;
        ux = pay[q];
        uy = pay[q + 1];
        su = uint(pay[q + 2]);
        if (dx >= 0 && dx < a.nbx)
        {
            const int q2 = q + 3 * dir;
            rx = pay[q2];
            ry = pay[q2 + 1];
            sr = uint(pay[q2 + 2]);
        }
    }
    lx = clampi(lx, L.l0, L.l1 - 1);
    ly = clampi(ly, L.l2, L.l3 - 1);
    ux = clampi(ux, L.l0, L.l1 - 1);
    uy = clampi(uy, L.l2, L.l3 - 1);
    rx = clampi(rx, L.l0, L.l1 - 1);
    ry = clampi(ry, L.l2, L.l3 - 1);
    int px = lx, py = ly;
    uint ps = sl;
    if (by > 0)
    {
        px = median3(lx, ux, rx);
        py = median3(ly, uy, ry);
        ps = max(sl, max(su, sr));
    }
    int vx[8], vy[8];
    vx[0] = px; vy[0] = py;
    vx[1] = lx; vy[1] = ly;
    vx[2] = ux; vy[2] = uy;
    vx[3] = rx; vy[3] = ry;
    vx[4] = pay[o]; vy[4] = pay[o + 1];
    int nv = 5;
    if (dx >= 0 && dx < a.nbx) { vx[nv] = pay[o + 3 * dir]; vy[nv] = pay[o + 3 * dir + 1]; nv++; }
    if (by + 1 < a.nby) { const int q = o + 3 * a.nbx; vx[nv] = pay[q]; vy[nv] = pay[q + 1]; nv++; }
    vx[nv] = 0; vy[nv] = a.fsh; nv++;
    bc.px = px;
    bc.py = py;
    bc.nlam = calc_nlambda_int(a.lambda, a.lsad, int(ps), by == 0 ? 1 : 0);
    bc.gx = 0;
    bc.gy = 0;
    bc.n = 4;
    [ForceUnroll] for (int i = 0; i < 5; i++)
        bc.c[i] = i < 4 ? vcode(vx[i], vy[i]) : -1;
    int n = 0;
    for (int i = 0; i < nv; i++)
    {
        const int x = clampi(vx[i], L.l0, L.l1 - 1), y = clampi(vy[i], L.l2, L.l3 - 1);
        bool dup = false;
        for (int j = 0; j < n; j++)
            dup = dup || (ox[j] == x && oy[j] == y);
        if (!dup)
        {
            ox[n] = x;
            oy[n] = y;
            n++;
        }
    }
    return n;
}

groupshared int n_code[8];

// one neighbour pass of the coarsest level (s4 / s1, r4 / r1: the level's source / reference plane; cs / cr: the super
// frames' buffers with chroma, else unused)
[ForceInline]
void nbr_body<let W16 : bool, let CH : bool, let BK : int, let DCT : int, let C4 : bool>(uint3 gid, uint3 gtid, G1Args a,
    StructuredBuffer<uint4> s4, StructuredBuffer<uint> s1, StructuredBuffer<uint4> r4, StructuredBuffer<uint> r1,
    StructuredBuffer<uint> cs, StructuredBuffer<uint> cr, RWStructuredBuffer<int> pay)
{
    const int tid = int(gtid.x), warp = tid >> 5, lane = tid & 31;
    const int b = int(gid.x) * 8 + warp, nblk = a.nbx * a.nby;
    int code = -1;
    if (b < nblk) // the same in every lane of a wave
    {
        const int bx = b % a.nbx, by = b / a.nbx, x0 = bx * a.stp, y0 = by * a.stpV;
        const Lim L = lim_of(a, x0, y0);
        int cx[8], cy[8];
        BCtx bc;
        const int n = nbr_cands(a, pay, L, bx, by, cx, cy, bc);
        const int rb = lane_rb<BK>(a, x0, y0, lane);
        const uint4 s = load8<W16>(s4, s1, rb, a.ns);
        const CLane cl = clane_bk<W16, CH, BK, C4>(cs, a, x0, y0, lane);
        const Q3 qq = q3_of<W16, CH, BK, C4>(s4, s1, cs, a, rb, x0, y0, lane);
        uint64_t best = ~0ull;
        uint bsad = 0;
        cand_search<W16, 1, CH, BK, DCT, C4>(REF_ONE, CREF_ARGS, a, rb, s, L, bc, cx, cy, n, false, 0, 0, true, -1, best, bsad);
        code = key_code(best);
        if (lane == 0)
            put_vec(a, pay, b, code, bsad);
    }
    if (gid.x == 0 && tid == 0)
    {
        pay[a.o_pay] = nblk * 3 + 1;
        if (a.words > 0)
        {
            pay[0] = a.words;
            pay[1] = 1;
        }
    }
    if (a.o_bins >= 0)
    {
        if (lane == 0)
            n_code[warp] = code;
        GroupMemoryBarrierWithGroupSync();
        if (tid < 8)
        {
            // one vote per distinct vector of the group
            const int c = n_code[tid];
            int k = 0;
            bool first = true;
            for (int j = 0; j < 8; j++)
                if (n_code[j] == c)
                {
                    k++;
                    if (j < tid)
                        first = false;
                }
            if (c >= 0 && first)
                hist_add(a, pay, c, k);
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<false, false, 0, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<true, false, 0, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<false, false, 0, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<true, false, 0, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_c(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<false, true, 0, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_c_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<true, true, 0, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_c_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<false, true, 0, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_c_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<true, true, 0, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_b(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<false, false, 1, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_b_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<true, false, 1, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_b_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<false, false, 1, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_b_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<true, false, 1, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_bc(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<false, true, 1, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_bc_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<true, true, 1, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_bc_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<false, true, 1, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_bc_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<true, true, 1, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_e(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<false, false, 2, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_e_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<true, false, 2, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_e_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<false, false, 2, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_e_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<true, false, 2, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_ec(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<false, true, 2, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_ec_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<true, true, 2, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_ec_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<false, true, 2, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_ec_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<true, true, 2, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_c4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<false, true, 0, 0, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_c4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<true, true, 0, 0, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_c4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<false, true, 0, 1, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_c4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<true, true, 0, 1, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_bc4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<false, true, 1, 0, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_bc4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<true, true, 1, 0, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_bc4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<false, true, 1, 1, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_bc4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<true, true, 1, 1, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_ec4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<false, true, 2, 0, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_ec4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<true, true, 2, 0, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_ec4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<false, true, 2, 1, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_ec4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<true, true, 2, 1, true>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

// ---- finer levels, refinement passes: one wave per block, 8 blocks per group ----------------------------------------
// A search in scan order takes, for every block below the coarsest level, the vectors of the blocks searched before it
// in the same level as candidates without the new-vector penalty: the side neighbour searched before it in its row (the
// left one, with meander on odd rows the right one), the upper one, and the lower one on the other side (that block is
// not searched yet: its prediction interpolated from the level above; in the last row the upper one on the other side),
// each the zero vector where missing, and their component median. The level's search (k_g1_cells / k_g1_plain ...) takes
// the level above's vectors instead, so that every block runs in parallel. These passes run after it (optional, a fixed
// count): every block of a pass takes the vectors of the pass before (a.o_ppay: that pass's size word, the same block
// grid) as its neighbours' vectors, with the cost rules of the scan-order search: the predictor interpolated from the
// level above (the lambda term's centre, its SAD fading the lambda; the first row: no lambda term), the four vectors
// above with the lambda term but no new-vector penalty, the zero and the global vector with their penalties; then the
// level's search around the best. A
// vector travels one block per pass; all blocks of a pass are independent, so the result does not depend on the order
// the blocks run in.
int fnbr_cands(G1Args a, RWStructuredBuffer<int> pay, Lim L, int gx, int gy, int bx, int by, inout int ox[8],
    inout int oy[8], out BCtx bc)
{
    const int dir = (a.meander != 0 && (by & 1) != 0) ? -1 : 1; // the row's scan direction
    const int o = a.o_ppay + 1 + 3 * (by * a.nbx + bx);
    const int sx = bx - dir, dx = bx + dir; // the side searched before in a scan, the other side
    const bool side = sx >= 0 && sx < a.nbx, other = dx >= 0 && dx < a.nbx;
    int ip, jp, ps;
    interp_pred(a, pay, bx, by, ip, jp, ps);
    int lx = 0, ly = a.fsh, ux = 0, uy = a.fsh, rx = 0, ry = a.fsh;
    if (side)
    {
        lx = pay[o - 3 * dir];
        ly = pay[o - 3 * dir + 1];
    }
    if (by > 0)
    {
        ux = pay[o - 3 * a.nbx];
        uy = pay[o - 3 * a.nbx + 1];
    }
    if (by + 1 < a.nby && other)
    {
        int t;
        interp_pred(a, pay, dx, by + 1, rx, ry, t);
    }
    else if (by > 0 && other)
    {
        const int q = o - 3 * a.nbx + 3 * dir;
        rx = pay[q];
        ry = pay[q + 1];
    }
    lx = clampi(lx, L.l0, L.l1 - 1);
    ly = clampi(ly, L.l2, L.l3 - 1);
    ux = clampi(ux, L.l0, L.l1 - 1);
    uy = clampi(uy, L.l2, L.l3 - 1);
    rx = clampi(rx, L.l0, L.l1 - 1);
    ry = clampi(ry, L.l2, L.l3 - 1);
    int mx = lx, my = ly;
    if (by > 0)
    {
        mx = median3(lx, ux, rx);
        my = median3(ly, uy, ry);
    }
    int vx[8], vy[8];
    int nv = 0;
    vx[nv] = ip; vy[nv] = jp; nv++;
    vx[nv] = mx; vy[nv] = my; nv++;
    vx[nv] = lx; vy[nv] = ly; nv++;
    vx[nv] = ux; vy[nv] = uy; nv++;
    vx[nv] = rx; vy[nv] = ry; nv++;
    vx[nv] = 0; vy[nv] = a.fsh; nv++;
    if (a.o_cgk >= 0) { vx[nv] = gx; vy[nv] = gy; nv++; }
    bc.px = clampi(ip, L.l0, L.l1 - 1);
    bc.py = clampi(jp, L.l2, L.l3 - 1);
    bc.nlam = calc_nlambda_int(a.lambda, a.lsad, ps, by == 0 ? 1 : 0);
    bc.gx = clampi(gx, L.l0, L.l1 - 1);
    bc.gy = clampi(gy, L.l2, L.l3 - 1);
    bc.n = 4;
    bc.c[0] = vcode(mx, my);
    bc.c[1] = vcode(lx, ly);
    bc.c[2] = vcode(ux, uy);
    bc.c[3] = vcode(rx, ry);
    bc.c[4] = -1;
    int n = 0;
    for (int i = 0; i < nv; i++)
    {
        const int x = clampi(vx[i], L.l0, L.l1 - 1), y = clampi(vy[i], L.l2, L.l3 - 1);
        bool dup = false;
        for (int j = 0; j < n; j++)
            dup = dup || (ox[j] == x && oy[j] == y);
        if (!dup)
        {
            ox[n] = x;
            oy[n] = y;
            n++;
        }
    }
    return n;
}

groupshared int f_code[8];

// one refinement pass of a finer level (s4 / s1: the level's source plane; REF: the reference plane, pel 2 its four
// sub-sample planes, pel 4 the super frame's buffer; cs / cr: the super frames' buffers with chroma, else unused)
[ForceInline]
void fnbr_body<let W16 : bool, let PEL : int, let CH : bool, let BK : int, let DCT : int, let C4 : bool>(uint3 gid,
    uint3 gtid, G1Args a_in, StructuredBuffer<uint4> s4, StructuredBuffer<uint> s1, REF_PARAMS, StructuredBuffer<uint> cs,
    StructuredBuffer<uint> cr, RWStructuredBuffer<int> pay)
{
    const G1Args a = dw_of<DCT>(a_in, pay);
    const int tid = int(gtid.x), warp = tid >> 5, lane = tid & 31;
    const int b = int(gid.x) * 8 + warp, nblk = a.nbx * a.nby;
    int code = -1;
    if (b < nblk) // the same in every lane of a wave
    {
        const int bx = b % a.nbx, by = b / a.nbx, x0 = bx * a.stp, y0 = by * a.stpV;
        const Lim L = lim_of(a, x0, y0);
        int gx, gy;
        global_of(a, pay, gx, gy);
        int cx[8], cy[8];
        BCtx bc;
        const int n = fnbr_cands(a, pay, L, gx, gy, bx, by, cx, cy, bc);
        // 16-wide blocks of at most 8 rows: two positions at a time (as k_g1_plain)
        const bool d2 = BK == 0 && a.bsz == 16 && a.bszV <= 8;
        const int ln = d2 ? (lane & 15) : lane;
        const int rb = lane_rb<BK>(a, x0, y0, ln);
        const uint4 s = load8<W16>(s4, s1, rb, a.ns);
        const CLane cl = clane_bk<W16, CH, BK, C4>(cs, a, x0, y0, ln);
        Q3 qq = q3_of<W16, CH, BK, C4>(s4, s1, cs, a, rb, x0, y0, ln);
        qq.d2 = d2;
        uint64_t best = ~0ull;
        uint bsad = 0;
        cand_search<W16, PEL, CH, BK, DCT, C4>(REF_ARGS, CREF_ARGS, a, rb, s, L, bc, cx, cy, n, false, 0, 0, true, -1, best, bsad);
        code = key_code(best);
        if (lane == 0)
            put_vec(a, pay, b, code, bsad);
    }
    if (gid.x == 0 && tid == 0)
    {
        pay[a.o_pay] = nblk * 3 + 1;
        if (a.words > 0)
        {
            pay[0] = a.words;
            pay[1] = 1;
        }
    }
    if (a.o_bins >= 0)
    {
        if (lane == 0)
            f_code[warp] = code;
        GroupMemoryBarrierWithGroupSync();
        if (tid < 8)
        {
            // one vote per distinct vector of the group
            const int c = f_code[tid];
            int k = 0;
            bool first = true;
            for (int j = 0; j < 8; j++)
                if (f_code[j] == c)
                {
                    k++;
                    if (j < tid)
                        first = false;
                }
            if (c >= 0 && first)
                hist_add(a, pay, c, k);
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 1, false, 0, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 1, false, 0, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 1, false, 0, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 1, false, 0, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_c(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 1, true, 0, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_c_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 1, true, 0, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_c_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 1, true, 0, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_c_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 1, true, 0, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_b(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 1, false, 1, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_b_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 1, false, 1, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_b_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 1, false, 1, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_b_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 1, false, 1, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_bc(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 1, true, 1, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_bc_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 1, true, 1, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_bc_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 1, true, 1, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_bc_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 1, true, 1, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_e(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 1, false, 2, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_e_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 1, false, 2, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_e_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 1, false, 2, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_e_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 1, false, 2, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_ec(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 1, true, 2, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_ec_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 1, true, 2, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_ec_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 1, true, 2, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_ec_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 1, true, 2, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_c4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 1, true, 0, 0, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_c4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 1, true, 0, 0, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_c4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 1, true, 0, 1, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_c4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 1, true, 0, 1, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_bc4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 1, true, 1, 0, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_bc4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 1, true, 1, 0, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_bc4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 1, true, 1, 1, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_bc4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 1, true, 1, 1, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_ec4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 1, true, 2, 0, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_ec4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 1, true, 2, 0, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_ec4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 1, true, 2, 1, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_ec4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 1, true, 2, 1, true>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 2, false, 0, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 2, false, 0, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 2, false, 0, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 2, false, 0, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_c(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 2, true, 0, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_c_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 2, true, 0, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_c_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 2, true, 0, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_c_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 2, true, 0, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_b(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 2, false, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_b_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 2, false, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_b_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 2, false, 1, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_b_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 2, false, 1, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_bc(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 2, true, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_bc_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 2, true, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_bc_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 2, true, 1, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_bc_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 2, true, 1, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_e(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 2, false, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_e_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 2, false, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_e_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 2, false, 2, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_e_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 2, false, 2, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_ec(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 2, true, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_ec_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 2, true, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_ec_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 2, true, 2, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_ec_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 2, true, 2, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_c4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 2, true, 0, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_c4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 2, true, 0, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_c4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 2, true, 0, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_c4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 2, true, 0, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_bc4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 2, true, 1, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_bc4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 2, true, 1, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_bc4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 2, true, 1, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_bc4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 2, true, 1, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_ec4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 2, true, 2, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_ec4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 2, true, 2, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_ec4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 2, true, 2, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_ec4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 2, true, 2, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 4, false, 0, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 4, false, 0, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 4, false, 0, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 4, false, 0, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_c(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 4, true, 0, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_c_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 4, true, 0, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_c_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 4, true, 0, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_c_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 4, true, 0, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_b(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 4, false, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_b_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 4, false, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_b_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 4, false, 1, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_b_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 4, false, 1, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_bc(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 4, true, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_bc_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 4, true, 1, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_bc_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 4, true, 1, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_bc_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 4, true, 1, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_e(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 4, false, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_e_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 4, false, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_e_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 4, false, 2, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_e_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 4, false, 2, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_ec(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 4, true, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_ec_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 4, true, 2, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_ec_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 4, true, 2, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_ec_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 4, true, 2, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_c4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 4, true, 0, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_c4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 4, true, 0, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_c4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 4, true, 0, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_c4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 4, true, 0, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_bc4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 4, true, 1, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_bc4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 4, true, 1, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_bc4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 4, true, 1, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_bc4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 4, true, 1, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_ec4(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 4, true, 2, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_ec4_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 4, true, 2, 0, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_ec4_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 4, true, 2, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_ec4_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 4, true, 2, 1, true>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

// ---- any block geometry (BK 3): the one-wave-per-block kernels ------------------------------
// _w luma, _wc luma + chroma (4:2:0, 4:2:2 and 4:4:4: the chroma is read per position, see csad_w); single form
// only (a pair runs as two single searches); _d SATD, _16 16-bit samples. Generated from the 32x32 entries.

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_w(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<false, false, 3, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_w_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<true, false, 3, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_w(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 1, false, 3, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_w_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 1, false, 3, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_w(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 8, false, 3, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_w_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 8, false, 3, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_w(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 4, false, 3, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_w_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 4, false, 3, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_w(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 2, false, 3, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_w_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 2, false, 3, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_w(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 1, false, 3, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_w_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 1, false, 3, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_w(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 2, false, 3, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_w_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 2, false, 3, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_wc(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<false, true, 3, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_wc_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<true, true, 3, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_wc(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 1, true, 3, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_wc_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 1, true, 3, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_wc(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 8, true, 3, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_wc_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 8, true, 3, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_wc(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 4, true, 3, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_wc_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 4, true, 3, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_wc(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 2, true, 3, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_wc_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 2, true, 3, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_wc(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 1, true, 3, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_wc_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 1, true, 3, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_wc(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 2, true, 3, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_wc_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 2, true, 3, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_w(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 4, false, 3, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_w_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 4, false, 3, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_w(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 4, false, 3, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_w_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 4, false, 3, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_wc(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 4, true, 3, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_wc_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 4, true, 3, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_wc(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 4, true, 3, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_wc_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 4, true, 3, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_w_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<false, false, 3, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_w_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<true, false, 3, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_wc_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<false, true, 3, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_wc_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    top_body_c<true, true, 3, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_w_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 1, false, 3, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_w_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 1, false, 3, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_wc_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 1, true, 3, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_wc_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 1, true, 3, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_w_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 8, false, 3, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_w_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 8, false, 3, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_wc_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 8, true, 3, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pgrp_wc_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 8, true, 3, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_w_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 4, false, 3, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_w_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 4, false, 3, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_wc_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<false, 4, true, 3, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_g1_pgrp4_wc_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    pgrp_body_c<true, 4, true, 3, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_w_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 2, false, 3, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_w_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 2, false, 3, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_wc_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 2, true, 3, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p2_wc_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 2, true, 3, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_w_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 4, false, 3, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_w_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 4, false, 3, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_wc_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<false, 4, true, 3, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_p4_wc_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    plain_body_c<true, 4, true, 3, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_w_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 1, false, 3, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_w_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 1, false, 3, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_wc_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 1, true, 3, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_wc_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 1, true, 3, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_w_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 2, false, 3, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_w_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 2, false, 3, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_wc_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 2, true, 3, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p2_wc_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 2, true, 3, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_w_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 4, false, 3, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_w_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 4, false, 3, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_wc_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<false, 4, true, 3, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_g1_bres_p4_wc_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    bres_body_c<true, 4, true, 3, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_w(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<false, false, 3, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_w_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<true, false, 3, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_w_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<false, false, 3, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_w_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<true, false, 3, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_wc(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<false, true, 3, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_wc_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<true, true, 3, 0, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_wc_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<false, true, 3, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_nbr_wc_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    nbr_body<true, true, 3, 1, false>(gid, gtid, a, s4, s1, r4, r1, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_w(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 1, false, 3, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_w_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 1, false, 3, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_w_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 1, false, 3, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_w_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 1, false, 3, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_wc(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 1, true, 3, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_wc_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 1, true, 3, 0, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_wc_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 1, true, 3, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_wc_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 1, true, 3, 1, false>(gid, gtid, a, s4, s1, REF_ONE, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_w(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 2, false, 3, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_w_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 2, false, 3, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_w_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 2, false, 3, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_w_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 2, false, 3, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_wc(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 2, true, 3, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_wc_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 2, true, 3, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_wc_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 2, true, 3, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p2_wc_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 2, true, 3, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_w(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 4, false, 3, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_w_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 4, false, 3, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_w_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 4, false, 3, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_w_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 4, false, 3, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_wc(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 4, true, 3, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_wc_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 4, true, 3, 0, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_wc_d(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<false, 4, true, 3, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_fnbr_p4_wc_d_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h,
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d,
    uniform StructuredBuffer<uint> r1d, uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr,
    uniform RWStructuredBuffer<int> pay)
{
    fnbr_body<true, 4, true, 3, 1, false>(gid, gtid, a, s4, s1, REF_ARGS, cs, cr, pay);
}

#ifdef MVG_G1_SPEC
// ---- general one-wave-per-block entry points ------------------------------------------------------------------------
// k_g1_plain_g_<layout>_p<pel>[_x2]: one entry point per parameter list, pel and block layout BK (l: 16x16 layout luma
// without chroma parameters, c: 16x16 layout with them, b: 32x32, e: 8x8, w: any geometry). 8/16-bit samples, chroma
// (4:2:0 / 4:2:2 / 4:4:4) and SATD are run-time values (V_*): on SPIR-V the specialization constants SC_W16, SC_CH,
// SC_C4 and SC_DCT (the backend makes one pipeline per set), on CUDA bits 4..7 of G1Args fopt. A launch of a
// fixed-parameter name (k_g1_plain_p2_bc_x2_16, ...) that has no kernel of its own runs this code with the values of
// that name. The parameter lists are those of the fixed-parameter kernels of the same layout and pel.
#ifdef MVG_SLANG_CUDA
#define G1G_SET g1_rt = a.fopt;
#else
#define G1G_SET
#endif
#define G1G_L1 uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4, \
    uniform StructuredBuffer<uint> r1
#define G1G_L2 G1G_L1, uniform StructuredBuffer<uint4> r4h, uniform StructuredBuffer<uint> r1h, \
    uniform StructuredBuffer<uint4> r4v, uniform StructuredBuffer<uint> r1v, uniform StructuredBuffer<uint4> r4d, \
    uniform StructuredBuffer<uint> r1d
#define G1G_Q2 uniform StructuredBuffer<uint4> q4h, uniform StructuredBuffer<uint> q1h, \
    uniform StructuredBuffer<uint4> q4v, uniform StructuredBuffer<uint> q1v, uniform StructuredBuffer<uint4> q4d, \
    uniform StructuredBuffer<uint> q1d
#define G1G_PAY uniform RWStructuredBuffer<int> pay
#define G1G_PAY2 uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> pay2
#define G1G_CSR uniform StructuredBuffer<uint> cs, uniform StructuredBuffer<uint> cr
#define G1G_CAB uniform StructuredBuffer<uint> ca, uniform StructuredBuffer<uint> cb
#define G1G_PL1 G1G_L1, G1G_PAY
#define G1G_PL2 G1G_L2, G1G_PAY
#define G1G_PC1 G1G_L1, G1G_CSR, G1G_PAY
#define G1G_PC2 G1G_L2, G1G_CSR, G1G_PAY
#define G1G_PX1 G1G_L1, G1G_CAB, G1G_PAY2
#define G1G_PX2 G1G_L2, G1G_Q2, G1G_CAB, G1G_PAY2

// single search: PRM the parameter list, REF the reference planes, CS / CR the chroma buffers
#define G1G_ONE(NM, PEL, BK, PRM, REF, CS, CR) \
[shader("compute")] \
[numthreads(256, 1, 1)] \
void NM(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a, PRM) \
{ \
    G1G_SET \
    plain_body_c<false, PEL, false, BK, 0, false>(gid, gtid, a, s4, s1, REF, CS, CR, pay); \
}

// pair: z 0 frame A against B into pay, z 1 B against A into pay2 (as the fixed-parameter pair kernels; CUDA: buffers
// picked by z, one call of the body)
#ifdef MVG_SLANG_CUDA
#define G1G_SEL_1 PAIR_SEL1
#define G1G_SEL_2 PAIR_SEL2
#define G1G_SEL_4 PAIR_SEL2
#define G1G_XREF_1 XREF_ONE
#define G1G_XREF_2 XREF_ARGS
#define G1G_XREF_4 XREF_ARGS
#define G1G_TWO(NM, PEL, BK, PRM, REF, REFA, CA, CB) \
[shader("compute")] \
[numthreads(256, 1, 1)] \
void NM(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a, PRM) \
{ \
    G1G_SET \
    G1G_SEL_##PEL \
    StructuredBuffer<uint> xcs = z1 ? CB : CA; \
    StructuredBuffer<uint> xcr = z1 ? CA : CB; \
    plain_body_c<false, PEL, false, BK, 0, false>(gid, gtid, a, xs4, xs1, G1G_XREF_##PEL, xcs, xcr, xp); \
}
#else
#define G1G_TWO(NM, PEL, BK, PRM, REF, REFA, CA, CB) \
[shader("compute")] \
[numthreads(256, 1, 1)] \
void NM(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a, PRM) \
{ \
    if (gid.z == 0) \
        plain_body_c<false, PEL, false, BK, 0, false>(gid, gtid, a, s4, s1, REF, CA, CB, pay); \
    else \
        plain_body_c<false, PEL, false, BK, 0, false>(gid, gtid, a, r4, r1, REFA, CB, CA, pay2); \
}
#endif

G1G_ONE(k_g1_plain_g_l_p1, 1, 0, G1G_PL1, REF_ONE, s1, r1)
G1G_ONE(k_g1_plain_g_l_p2, 2, 0, G1G_PL2, REF_ARGS, s1, r1)
G1G_ONE(k_g1_plain_g_l_p4, 4, 0, G1G_PL2, REF_ARGS, s1, r1)
G1G_TWO(k_g1_plain_g_l_p1_x2, 1, 0, PAIR_PEL1, REF_ONE, REF_ONE_A, s1, r1)
G1G_TWO(k_g1_plain_g_l_p2_x2, 2, 0, PAIR_PEL2, REF_ARGS, REF_ARGS_A, s1, r1)
G1G_TWO(k_g1_plain_g_l_p4_x2, 4, 0, PAIR_PEL2, REF_ARGS, REF_ARGS_A, s1, r1)

G1G_ONE(k_g1_plain_g_c_p1, 1, 0, G1G_PC1, REF_ONE, cs, cr)
G1G_ONE(k_g1_plain_g_c_p2, 2, 0, G1G_PC2, REF_ARGS, cs, cr)
G1G_ONE(k_g1_plain_g_c_p4, 4, 0, G1G_PC2, REF_ARGS, cs, cr)
G1G_TWO(k_g1_plain_g_c_p1_x2, 1, 0, G1G_PX1, REF_ONE, REF_ONE_A, ca, cb)
G1G_TWO(k_g1_plain_g_c_p2_x2, 2, 0, G1G_PX2, REF_ARGS, REF_ARGS_A, ca, cb)
G1G_TWO(k_g1_plain_g_c_p4_x2, 4, 0, G1G_PX2, REF_ARGS, REF_ARGS_A, ca, cb)

G1G_ONE(k_g1_plain_g_b_p1, 1, 1, G1G_PC1, REF_ONE, cs, cr)
G1G_ONE(k_g1_plain_g_b_p2, 2, 1, G1G_PC2, REF_ARGS, cs, cr)
G1G_ONE(k_g1_plain_g_b_p4, 4, 1, G1G_PC2, REF_ARGS, cs, cr)
G1G_TWO(k_g1_plain_g_b_p1_x2, 1, 1, G1G_PX1, REF_ONE, REF_ONE_A, ca, cb)
G1G_TWO(k_g1_plain_g_b_p2_x2, 2, 1, G1G_PX2, REF_ARGS, REF_ARGS_A, ca, cb)
G1G_TWO(k_g1_plain_g_b_p4_x2, 4, 1, G1G_PX2, REF_ARGS, REF_ARGS_A, ca, cb)

G1G_ONE(k_g1_plain_g_e_p1, 1, 2, G1G_PC1, REF_ONE, cs, cr)
G1G_ONE(k_g1_plain_g_e_p2, 2, 2, G1G_PC2, REF_ARGS, cs, cr)
G1G_ONE(k_g1_plain_g_e_p4, 4, 2, G1G_PC2, REF_ARGS, cs, cr)
G1G_TWO(k_g1_plain_g_e_p1_x2, 1, 2, G1G_PX1, REF_ONE, REF_ONE_A, ca, cb)
G1G_TWO(k_g1_plain_g_e_p2_x2, 2, 2, G1G_PX2, REF_ARGS, REF_ARGS_A, ca, cb)
G1G_TWO(k_g1_plain_g_e_p4_x2, 4, 2, G1G_PX2, REF_ARGS, REF_ARGS_A, ca, cb)

G1G_ONE(k_g1_plain_g_w_p1, 1, 3, G1G_PC1, REF_ONE, cs, cr)
G1G_ONE(k_g1_plain_g_w_p2, 2, 3, G1G_PC2, REF_ARGS, cs, cr)
G1G_ONE(k_g1_plain_g_w_p4, 4, 3, G1G_PC2, REF_ARGS, cs, cr)
#endif
