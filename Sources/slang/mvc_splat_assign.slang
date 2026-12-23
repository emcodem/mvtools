// The vector assignment (k_assign) of SplatFps, included by splat_hot.slang (fast variant, entry k_assign) and by
// mvc_splat_kernels.slang for the exact variant (entry k_assign_x; its launcher is compiled without a * b + c
// contraction, so the sums round as the CPU's). The same arithmetic as k_assign in Sources/cuda/mvcuda_splat_mo.cuh.

static const int MAX_COSTS = 32;
static const float NO_SIDE_ERROR = 1.0e4f;

struct Bias { float b[MAX_COSTS]; }

// The first copy of candidate c in the block (the plane that holds its vectors and its error): forward side
// as_rep[c], backward side as_rep[MAX_COSTS + c]. Filled by the entry point before assign_body (all threads pass its
// first barrier before they read).
groupshared int as_rep[2 * MAX_COSTS];
// The candidates of a side that can win, in their order (forward side from 0, backward side from MAX_COSTS): plane,
// cost; as_n: their number per side. A candidate with the vectors and the error of an earlier one (the same first
// copy) and no lower cost is left out: every pair with it costs at least as much as the same pair with the earlier
// one (the sums differ in one addend only, and a float sum does not fall when an addend grows), and equal costs go
// to the lower index. The zero vector (the last candidate) is its own first copy and stays the last one.
groupshared int as_live[2 * MAX_COSTS];
groupshared int as_pl[2 * MAX_COSTS];
groupshared float as_sb[2 * MAX_COSTS];
groupshared int as_n[2];

// the identity: every candidate in its own plane
void assign_own_planes(int tid)
{
    if (tid < 2 * MAX_COSTS)
        as_rep[tid] = tid % MAX_COSTS;
}

// as_pl, as_sb, as_n from as_rep and the costs of the n candidates (ends behind a barrier)
void assign_live(int tid, int n, Bias bias)
{
    const int s = tid / MAX_COSTS * MAX_COSTS, c = tid % MAX_COSTS;
    const bool in_set = tid < 2 * MAX_COSTS && c < n;
    GroupMemoryBarrierWithGroupSync();
    if (in_set)
    {
        int live = 1;
        for (int j = 0; j < c; j++)
            if (as_rep[s + j] == as_rep[s + c] && bias.b[j] <= bias.b[c])
                live = 0;
        as_live[tid] = live;
    }
    GroupMemoryBarrierWithGroupSync();
    if (in_set && as_live[tid] != 0)
    {
        int r = 0;
        for (int j = 0; j < c; j++)
            r += as_live[s + j];
        as_pl[s + r] = as_rep[s + c];
        as_sb[s + r] = bias.b[c];
        if (c == n - 1)
            as_n[s / MAX_COSTS] = r + 1;
    }
    GroupMemoryBarrierWithGroupSync();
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

// The pair search: the lowest cost over all pairs (forward candidate i, backward candidate p; nf, nb of them, as
// positions in as_pl / as_sb); among equal costs the
// lowest i, then the lowest p. The backward candidates are held in registers in chunks of PAIR_CHUNK; one call covers
// the backward candidates p0 .. p0 + PAIR_CHUNK - 1 and takes a pair of equal cost to the best of an earlier chunk only
// with a lower i (ib, pb: i and p of the best pair so far, -1: none). One chunk per call keeps the registers of a
// single chunk, which sets the occupancy of the kernel.
static const int PAIR_CHUNK = 16;

// forward candidate i cannot supply the best pair: lb = a lower bound of its pair costs, ib = the forward candidate of
// the best pair so far
bool pair_cut(float lb, float best, int i, int ib) { return !(lb < best || (lb == best && i < ib)); }

// A cap of the lowest pair cost, known before the search: cost = the cost of one pair (the candidates with the lowest
// error + cost of each side) plus a margin far above the rounding of its sums, so that it is never below the cost
// the search computes for that pair; ef / bf = the lowest error / candidate cost of the forward side. A backward
// candidate p with (ef + error p) + (cost p + bf) > cost cannot be in the best pair: no sum of the search is below
// that bound (speed-change and length terms are >= 0, a float sum does not fall when an addend grows). Without a
// length cost >= 0 the cap is +inf (nothing is left out).
struct PairCap { float cost, ef, bf; }

PairCap pair_cap(StructuredBuffer<float> rf, StructuredBuffer<float> ef, StructuredBuffer<float> rb,
    StructuredBuffer<float> eb, int nf, int nb, int np, int k, float lam, float lenc)
{
    PairCap cap;
    cap.cost = INF;
    cap.ef = INF;
    cap.bf = INF;
    float mf = INF, mb = INF, ei = 0.0f, ep = 0.0f;
    int i0 = -1, q0 = -1;
    for (int i = 0; i < nf; i++)
    {
        const float v = ef[as_pl[i] * np + k];
        cap.ef = min(cap.ef, v);
        cap.bf = min(cap.bf, as_sb[i]);
        if (v + as_sb[i] < mf)
        {
            mf = v + as_sb[i];
            ei = v;
            i0 = i;
        }
    }
    for (int q = 0; q < nb; q++)
    {
        const float v = eb[as_pl[MAX_COSTS + q] * np + k];
        if (v + as_sb[MAX_COSTS + q] < mb)
        {
            mb = v + as_sb[MAX_COSTS + q];
            ep = v;
            q0 = q;
        }
    }
    if (i0 < 0 || q0 < 0 || !(lenc >= 0.0f))
        return cap;
    float cx = 0.0f, cy = 0.0f, ox = 0.0f, oy = 0.0f;
    if (i0 < nf - 1)
    {
        cx = rf[2 * as_pl[i0] * np + k];
        cy = rf[(2 * as_pl[i0] + 1) * np + k];
    }
    if (q0 < nb - 1)
    {
        ox = rb[2 * as_pl[MAX_COSTS + q0] * np + k];
        oy = rb[(2 * as_pl[MAX_COSTS + q0] + 1) * np + k];
    }
    const float t = (ei + lenc * (abs(cx) + abs(cy))) + (ep + lenc * (abs(ox) + abs(oy)));
    const float pen = lam * (abs(cx + ox) + abs(cy + oy)), sb = as_sb[MAX_COSTS + q0] + as_sb[i0];
    cap.cost = ((t + pen) + sb) + 1.0e-5f * (abs(t) + abs(pen) + abs(sb));
    return cap;
}

void assign_pairs<let p0 : int>(StructuredBuffer<float> rf, StructuredBuffer<float> ef, StructuredBuffer<float> rb,
    StructuredBuffer<float> eb, int nf, int nb, int np, int k, float lam, float lenc, PairCap cap, inout float best,
    inout float vx, inout float vy, inout float e, inout int ib, inout int pb)
{
    static const int NB = PAIR_CHUNK, NQ = 4, Q = NB / NQ;
    const bool prune = lam > 0.0f;
    float ox[NB], oy[NB], lp[NB];
    [ForceUnroll]
    for (int j = 0; j < NB; j++)
    {
        // The error without a per-p guard: a load from a valid (clamped) index, then selects; entries p >= nb and
        // those left out get lp = +inf, so their pair costs are +inf (or NaN) and never pass a strict < (the same
        // result as skipping them).
        const int p = p0 + j;
        const int pc = clamp(p, 0, max(nb - 2, 0)), pe = min(p, nb - 1);
        const int pp = as_pl[MAX_COSTS + pc];
        // The error first: a candidate whose pairs all cost more than the cap is left out and its vector is not
        // read (a branch around the two loads: they are what it saves).
        const float ep = eb[as_pl[MAX_COSTS + pe] * np + k];
        const bool use = p < nb && !((cap.ef + ep) + (as_sb[MAX_COSTS + pe] + cap.bf) > cap.cost);
        ox[j] = 0.0f;
        oy[j] = 0.0f;
        if (use && p < nb - 1)
        {
            ox[j] = rb[2 * pp * np + k];
            oy[j] = rb[(2 * pp + 1) * np + k];
        }
        lp[j] = select(use, ep + lenc * (abs(ox[j]) + abs(oy[j])), INF);
    }
    float lpmin = INF, bmin = INF;
    [ForceUnroll]
    for (int j = 0; j < NB; j++)
    {
        lpmin = min(lpmin, lp[j]);
        bmin = min(bmin, select(p0 + j < nb, as_sb[MAX_COSTS + p0 + j], INF));
    }
    for (int i = 0; i < nf; i++)
    {
        // the error first: with a length cost >= 0 the bound without the length term is a lower one, and where it
        // already rules the candidate out, its vector is not read
        const float ei = ef[as_pl[i] * np + k];
        const float bi = as_sb[i];
        const float lb0 = (ei + lpmin) + (bmin + bi);
        if (prune && lenc >= 0.0f && (pair_cut(lb0, best, i, ib) || lb0 > cap.cost))
            continue;
        const int ic = as_pl[clamp(i, 0, max(nf - 2, 0))];
        const float cx = select(i < nf - 1, rf[2 * ic * np + k], 0.0f), cy = select(i < nf - 1, rf[(2 * ic + 1) * np + k], 0.0f);
        const float li = ei + lenc * (abs(cx) + abs(cy));
        if (prune && pair_cut((li + lpmin) + (bmin + bi), best, i, ib))
            continue;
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
                c = c + (as_sb[MAX_COSTS + p0 + jj] + bi);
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

// n = number of errors per side (candidates + zero; the entry point has filled as_rep); has_b == 0: forward side only
// (biased argmin); block 32 x 8.
// fwd / bwd: channels 0-2 written (vector, error); channel 3 is left to the caller.
void assign_body(uint3 gtid, uint3 gid, StructuredBuffer<float> rf, StructuredBuffer<float> ef,
    StructuredBuffer<float> rb, StructuredBuffer<float> eb, int has_b, int n, int w, int h, Bias bias, float lam,
    float thresh, float ratio, float lenc, RWStructuredBuffer<float> fwd, RWStructuredBuffer<float> bwd)
{
    assign_live(int(gtid.y) * 32 + int(gtid.x), n, bias);
    const int nf = as_n[0], nb = as_n[1];
    const int x = int(gid.x) * 32 + int(gtid.x), y = int(gid.y) * 8 + int(gtid.y);
    if (x >= w || y >= h)
        return;
    const int np = w * h, k = y * w + x;
    float best = INF, vx = 0.0f, vy = 0.0f, e = 0.0f, ovx = 0.0f, ovy = 0.0f, oe = 0.0f;
    if (has_b == 0)
    {
        for (int i = 0; i < nf; i++)
        {
            const int ip = as_pl[i];
            const float sx = i < nf - 1 ? rf[2 * ip * np + k] : 0.0f, sy = i < nf - 1 ? rf[(2 * ip + 1) * np + k] : 0.0f;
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
        for (int i = 0; i < nf; i++)
        {
            const int ip = as_pl[i];
            const float cx = i < nf - 1 ? rf[2 * ip * np + k] : 0.0f, cy = i < nf - 1 ? rf[(2 * ip + 1) * np + k] : 0.0f;
            const float ei = ef[as_pl[i] * np + k];
            const float c = (ei + lenc * (abs(cx) + abs(cy))) + as_sb[i];
            if (c < best)
            {
                best = c;
                vx = cx; vy = cy; e = ei;
            }
        }
        for (int p = 0; p < nb; p++)
        {
            const int pp = as_pl[MAX_COSTS + p];
            const float ox = p < nb - 1 ? rb[2 * pp * np + k] : 0.0f, oy = p < nb - 1 ? rb[(2 * pp + 1) * np + k] : 0.0f;
            const float ep = eb[as_pl[MAX_COSTS + p] * np + k];
            const float c = (ep + lenc * (abs(ox) + abs(oy))) + as_sb[MAX_COSTS + p];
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
        const PairCap cap = pair_cap(rf, ef, rb, eb, nf, nb, np, k, lam, lenc);
        assign_pairs<0>(rf, ef, rb, eb, nf, nb, np, k, lam, lenc, cap, best, vx, vy, e, ib, pb);
        if (nb > PAIR_CHUNK)
            assign_pairs<PAIR_CHUNK>(rf, ef, rb, eb, nf, nb, np, k, lam, lenc, cap, best, vx, vy, e, ib, pb);
        if (pb >= 0)
        {
            const int pp = as_pl[MAX_COSTS + pb];
            ovx = pb < nb - 1 ? rb[2 * pp * np + k] : 0.0f;
            ovy = pb < nb - 1 ? rb[(2 * pp + 1) * np + k] : 0.0f;
            oe = eb[as_pl[MAX_COSTS + pb] * np + k];
        }
    }
    occlusion_switch(vx, vy, e, ovx, ovy, oe, thresh, ratio);
    fwd[k] = vx; fwd[np + k] = vy; fwd[2 * np + k] = e;
    bwd[k] = ovx; bwd[np + k] = ovy; bwd[2 * np + k] = oe;
}

