// The vector assignment (k_assign) of SplatFps, included by splat_hot.slang (fast variant, entry k_assign) and by
// mvc_splat_kernels.slang for the exact variant (entry k_assign_x; its launcher is compiled without a * b + c
// contraction, so the sums round as the CPU's). The same arithmetic as k_assign in Sources/cuda/mvcuda_splat_mo.cuh.

static const int MAX_COSTS = 32;
static const float NO_SIDE_ERROR = 1.0e4f;

struct Bias { float b[MAX_COSTS]; }

groupshared float as_sb[MAX_COSTS];
// the plane that holds the vectors and the error of candidate c: forward side as_pl[c], backward side as_pl[MAX_COSTS + c]. Filled
// by the entry point before assign_body (all threads pass its first barrier before they read).
groupshared int as_pl[2 * MAX_COSTS];

// the identity: every candidate in its own plane
void assign_own_planes(int tid)
{
    if (tid < 2 * MAX_COSTS)
        as_pl[tid] = tid % MAX_COSTS;
}

void occlusion_switch(inout float vx, inout float vy, float e, inout float ox, inout float oy, float oe, float thresh,
    float ratio)
{
    if (e > oe)
    {
        if (e > thresh && e > ratio * oe)
        {
            vx = -ox;
            vy = -oy;
        }
    }
    else if (oe > thresh && oe > ratio * e)
    {
        ox = -vx;
        oy = -vy;
    }
}

// The pair search: the lowest cost over all pairs (forward candidate i, backward candidate p); among equal costs the
// lowest i, then the lowest p. The backward candidates are held in registers in chunks of PAIR_CHUNK; one call covers
// the backward candidates p0 .. p0 + PAIR_CHUNK - 1 and takes a pair of equal cost to the best of an earlier chunk only
// with a lower i (ib, pb: i and p of the best pair so far, -1: none). One chunk per call keeps the registers of a
// single chunk, which sets the occupancy of the kernel.
static const int PAIR_CHUNK = 16;

void assign_pairs<let p0 : int>(StructuredBuffer<float> rf, StructuredBuffer<float> ef, StructuredBuffer<float> rb,
    StructuredBuffer<float> eb, int n, int np, int k, float lam, float lenc, inout float best,
    inout float vx, inout float vy, inout float e, inout int ib, inout int pb)
{
    static const int NB = PAIR_CHUNK, NQ = 4, Q = NB / NQ;
    const bool prune = lam > 0.0f;
    float ox[NB], oy[NB], lp[NB];
    [ForceUnroll]
    for (int j = 0; j < NB; j++)
    {
        // Branch-free, without a per-p guard: loads from valid (clamped) indices, then selects; entries p >= n
        // get lp = +inf, so their pair costs are +inf (or NaN) and never pass a strict < (the same result as
        // skipping them). In the CUDA output, guards and ternaries around loads became branches whose predicates
        // Slang shares between the unrolled loops, which cost predicate spills.
        const int p = p0 + j;
        const int pc = clamp(p, 0, max(n - 2, 0)), pe = min(p, n - 1);
        const int pp = as_pl[MAX_COSTS + pc];
        ox[j] = select(p < n - 1, rb[2 * pp * np + k], 0.0f);
        oy[j] = select(p < n - 1, rb[(2 * pp + 1) * np + k], 0.0f);
        lp[j] = select(p < n, eb[as_pl[MAX_COSTS + pe] * np + k] + lenc * (abs(ox[j]) + abs(oy[j])), INF);
    }
    float lpmin = INF, bmin = INF;
    [ForceUnroll]
    for (int j = 0; j < NB; j++)
    {
        lpmin = min(lpmin, lp[j]);
        bmin = min(bmin, select(p0 + j < n, as_sb[p0 + j], INF));
    }
    for (int i = 0; i < n; i++)
    {
        const int ic = as_pl[clamp(i, 0, max(n - 2, 0))];
        const float cx = select(i < n - 1, rf[2 * ic * np + k], 0.0f), cy = select(i < n - 1, rf[(2 * ic + 1) * np + k], 0.0f);
        const float ei = ef[as_pl[i] * np + k];
        const float li = ei + lenc * (abs(cx) + abs(cy));
        const float bi = as_sb[i];
        if (prune)
        {
            const float lb = (li + lpmin) + (bmin + bi);
            if (!(lb < best || (lb == best && i < ib)))
                continue;
        }
        float qc[NQ];
        int qp[NQ];
        [ForceUnroll]
        for (int q = 0; q < NQ; q++)
        {
            qc[q] = INF;
            qp[q] = -1;
        }
        [ForceUnroll]
        for (int j = 0; j < Q; j++)
            [ForceUnroll]
            for (int q = 0; q < NQ; q++)
            {
                const int jj = q * Q + j;
                const float t = li + lp[jj];
                const float pen = lam * (abs(cx + ox[jj]) + abs(cy + oy[jj]));
                float c = t + pen;
                c = c + (as_sb[p0 + jj] + bi);
                if (c < qc[q])
                {
                    qc[q] = c;
                    qp[q] = p0 + jj;
                }
            }
        [ForceUnroll]
        for (int q = 1; q < NQ; q++)
            if (qc[q] < qc[0])
            {
                qc[0] = qc[q];
                qp[0] = qp[q];
            }
        if (qc[0] < best || (qc[0] == best && i < ib))
        {
            best = qc[0];
            vx = cx; vy = cy; e = ei;
            pb = qp[0];
            ib = i;
        }
    }
}

// n = number of errors per side (candidates + zero); has_b == 0: forward side only (biased argmin); block 32 x 8.
// fwd / bwd: channels 0-2 written (vector, error); channel 3 is left to the caller.
void assign_body(uint3 gtid, uint3 gid, StructuredBuffer<float> rf, StructuredBuffer<float> ef,
    StructuredBuffer<float> rb, StructuredBuffer<float> eb, int has_b, int n, int w, int h, Bias bias, float lam,
    float thresh, float ratio, float lenc, RWStructuredBuffer<float> fwd, RWStructuredBuffer<float> bwd)
{
    const int tid = int(gtid.y) * 32 + int(gtid.x);
    if (tid < MAX_COSTS)
        as_sb[tid] = bias.b[tid];
    GroupMemoryBarrierWithGroupSync();
    const int x = int(gid.x) * 32 + int(gtid.x), y = int(gid.y) * 8 + int(gtid.y);
    if (x >= w || y >= h)
        return;
    const int np = w * h, k = y * w + x;
    float best = INF, vx = 0.0f, vy = 0.0f, e = 0.0f, ovx = 0.0f, ovy = 0.0f, oe = 0.0f;
    if (has_b == 0)
    {
        for (int i = 0; i < n; i++)
        {
            const int ip = as_pl[i];
            const float sx = i < n - 1 ? rf[2 * ip * np + k] : 0.0f, sy = i < n - 1 ? rf[(2 * ip + 1) * np + k] : 0.0f;
            const float ei = ef[as_pl[i] * np + k];
            const float c = (ei + lenc * (abs(sx) + abs(sy))) + as_sb[i];
            if (c < best)
            {
                best = c;
                vx = sx;
                vy = sy;
                e = ei;
            }
        }
        fwd[k] = vx; fwd[np + k] = vy; fwd[2 * np + k] = e;
        bwd[k] = 0.0f; bwd[np + k] = 0.0f; bwd[2 * np + k] = NO_SIDE_ERROR;
        return;
    }
    if (lam == 0.0f)
    {
        float bb = INF;
        for (int i = 0; i < n; i++)
        {
            const int ip = as_pl[i];
            const float cx = i < n - 1 ? rf[2 * ip * np + k] : 0.0f, cy = i < n - 1 ? rf[(2 * ip + 1) * np + k] : 0.0f;
            const float ei = ef[as_pl[i] * np + k];
            const float c = (ei + lenc * (abs(cx) + abs(cy))) + as_sb[i];
            if (c < best)
            {
                best = c;
                vx = cx; vy = cy; e = ei;
            }
        }
        for (int p = 0; p < n; p++)
        {
            const int pp = as_pl[MAX_COSTS + p];
            const float ox = p < n - 1 ? rb[2 * pp * np + k] : 0.0f, oy = p < n - 1 ? rb[(2 * pp + 1) * np + k] : 0.0f;
            const float ep = eb[as_pl[MAX_COSTS + p] * np + k];
            const float c = (ep + lenc * (abs(ox) + abs(oy))) + as_sb[p];
            if (c < bb)
            {
                bb = c;
                ovx = ox; ovy = oy; oe = ep;
            }
        }
    }
    else
    {
        int ib = -1, pb = -1;
        assign_pairs<0>(rf, ef, rb, eb, n, np, k, lam, lenc, best, vx, vy, e, ib, pb);
        if (n > PAIR_CHUNK)
            assign_pairs<PAIR_CHUNK>(rf, ef, rb, eb, n, np, k, lam, lenc, best, vx, vy, e, ib, pb);
        if (pb >= 0)
        {
            const int pp = as_pl[MAX_COSTS + pb];
            ovx = pb < n - 1 ? rb[2 * pp * np + k] : 0.0f;
            ovy = pb < n - 1 ? rb[(2 * pp + 1) * np + k] : 0.0f;
            oe = eb[as_pl[MAX_COSTS + pb] * np + k];
        }
    }
    occlusion_switch(vx, vy, e, ovx, ovy, oe, thresh, ratio);
    fwd[k] = vx; fwd[np + k] = vy; fwd[2 * np + k] = e;
    bwd[k] = ovx; bwd[np + k] = ovy; bwd[2 * np + k] = oe;
}

