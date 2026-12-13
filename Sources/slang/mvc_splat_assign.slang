// The vector assignment (k_assign) of SplatFps, included by splat_hot.slang (fast variant, entry k_assign) and by
// mvc_splat_kernels.slang for the exact variant (entry k_assign_x; its launcher is compiled without a * b + c
// contraction, so the sums round as the CPU's). The same arithmetic as k_assign in Sources/cuda/mvcuda_splat_mo.cuh.

static const int MAX_COSTS = 32;
static const float NO_SIDE_ERROR = 1.0e4f;

struct Bias { float b[MAX_COSTS]; }

groupshared float as_sb[MAX_COSTS];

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

void assign_pairs<let NB : int>(MeR rf, StructuredBuffer<float> ef, MeR rb,
    StructuredBuffer<float> eb, int n, int np, int k, float lam, float lenc, inout float best, inout float vx,
    inout float vy, inout float e, inout float ovx, inout float ovy, inout float oe)
{
    float ox[NB], oy[NB], lp[NB];
    [ForceUnroll]
    for (int p = 0; p < NB; p++)
    {
        // Branch-free, without a per-p guard: loads from valid (clamped) indices, then selects; entries p >= n get
        // lp = +inf, so their pair costs are +inf (or NaN) and never pass a strict < (the same result as skipping
        // them). In the CUDA output, guards and ternaries around loads became branches whose predicates Slang shares
        // between the unrolled loops, which cost predicate spills.
        const int pc = clamp(p, 0, max(n - 2, 0)), pe = min(p, n - 1);
        ox[p] = select(p < n - 1, pl_ld(rb, 2 * pc * np + k), 0.0f);
        oy[p] = select(p < n - 1, pl_ld(rb, (2 * pc + 1) * np + k), 0.0f);
        lp[p] = select(p < n, eb[pe * np + k] + lenc * (abs(ox[p]) + abs(oy[p])), INF);
    }
    float lpmin = INF, bmin = INF;
    [ForceUnroll]
    for (int p = 0; p < NB; p++)
    {
        lpmin = min(lpmin, lp[p]);
        bmin = min(bmin, select(p < n, as_sb[p], INF));
    }
    const bool prune = lam > 0.0f;
    static const int NQ = 4, Q = NB / NQ;
    int pb = -1;
    for (int i = 0; i < n; i++)
    {
        const int ic = clamp(i, 0, max(n - 2, 0));
        const float cx = select(i < n - 1, pl_ld(rf, 2 * ic * np + k), 0.0f), cy = select(i < n - 1, pl_ld(rf, (2 * ic + 1) * np + k), 0.0f);
        const float ei = ef[i * np + k];
        const float li = ei + lenc * (abs(cx) + abs(cy));
        const float bi = as_sb[i];
        if (prune && !((li + lpmin) + (bmin + bi) < best))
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
                const int p = q * Q + j;
                const float t = li + lp[p];
                const float pen = lam * (abs(cx + ox[p]) + abs(cy + oy[p]));
                float c = t + pen;
                c = c + (as_sb[p] + bi);
                if (c < qc[q])
                {
                    qc[q] = c;
                    qp[q] = p;
                }
            }
        [ForceUnroll]
        for (int q = 1; q < NQ; q++)
            if (qc[q] < qc[0])
            {
                qc[0] = qc[q];
                qp[0] = qp[q];
            }
        if (qc[0] < best)
        {
            best = qc[0];
            vx = cx; vy = cy; e = ei;
            pb = qp[0];
        }
    }
    if (pb >= 0)
    {
        ovx = pb < n - 1 ? pl_ld(rb, 2 * pb * np + k) : 0.0f;
        ovy = pb < n - 1 ? pl_ld(rb, (2 * pb + 1) * np + k) : 0.0f;
        oe = eb[pb * np + k];
    }
}

// n = number of errors per side (candidates + zero); has_b == 0: forward side only (biased argmin); block 32 x 8
void assign_body(uint3 gtid, uint3 gid, MeR rf, StructuredBuffer<float> ef,
    MeR rb, StructuredBuffer<float> eb, int has_b, int n, int w, int h, Bias bias, float lam,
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
            const float sx = i < n - 1 ? pl_ld(rf, 2 * i * np + k) : 0.0f, sy = i < n - 1 ? pl_ld(rf, (2 * i + 1) * np + k) : 0.0f;
            const float c = (ef[i * np + k] + lenc * (abs(sx) + abs(sy))) + as_sb[i];
            if (c < best)
            {
                best = c;
                vx = sx;
                vy = sy;
                e = ef[i * np + k];
            }
        }
        fwd[k] = vx; fwd[np + k] = vy; fwd[2 * np + k] = e; fwd[3 * np + k] = 0.0f;
        bwd[k] = 0.0f; bwd[np + k] = 0.0f; bwd[2 * np + k] = NO_SIDE_ERROR; bwd[3 * np + k] = 0.0f;
        return;
    }
    if (lam == 0.0f)
    {
        float bb = INF;
        for (int i = 0; i < n; i++)
        {
            const float cx = i < n - 1 ? pl_ld(rf, 2 * i * np + k) : 0.0f, cy = i < n - 1 ? pl_ld(rf, (2 * i + 1) * np + k) : 0.0f;
            const float c = (ef[i * np + k] + lenc * (abs(cx) + abs(cy))) + as_sb[i];
            if (c < best)
            {
                best = c;
                vx = cx; vy = cy; e = ef[i * np + k];
            }
        }
        for (int p = 0; p < n; p++)
        {
            const float ox = p < n - 1 ? pl_ld(rb, 2 * p * np + k) : 0.0f, oy = p < n - 1 ? pl_ld(rb, (2 * p + 1) * np + k) : 0.0f;
            const float c = (eb[p * np + k] + lenc * (abs(ox) + abs(oy))) + as_sb[p];
            if (c < bb)
            {
                bb = c;
                ovx = ox; ovy = oy; oe = eb[p * np + k];
            }
        }
    }
    else if (n <= 16)
        assign_pairs<16>(rf, ef, rb, eb, n, np, k, lam, lenc, best, vx, vy, e, ovx, ovy, oe);
    else
        assign_pairs<MAX_COSTS>(rf, ef, rb, eb, n, np, k, lam, lenc, best, vx, vy, e, ovx, ovy, oe);
    occlusion_switch(vx, vy, e, ovx, ovy, oe, thresh, ratio);
    fwd[k] = vx; fwd[np + k] = vy; fwd[2 * np + k] = e; fwd[3 * np + k] = 0.0f;
    bwd[k] = ovx; bwd[np + k] = ovy; bwd[2 * np + k] = oe; bwd[3 * np + k] = 0.0f;
}

