// Small helper kernels of the MAnalyse call (the Slang forms of k_pay_init / k_pay_out): the cleared vector payload with
// its header words and the cleared global vector, and the copy of the payload to the pinned host buffer, both written
// by the SMs (a host-to-device or device-to-host copy would queue in the copy engine behind other calls' work).

import mvc_common;
import mvc_search;

static const int MAX_LEVELS = 12;

// payload header: total words, number of levels, per level the position and the value of its size word
struct PayHeader
{
    int words, nl;
    int pos[MAX_LEVELS], val[MAX_LEVELS];
};

// grid-stride loops over n words; nthreads = groups * 256 (the dispatch size)
[shader("compute")]
[numthreads(256, 1, 1)]
void k_pay_init_s(uint3 dtid : SV_DispatchThreadID, uniform RWStructuredBuffer<int> pay, uniform int n,
    uniform int nthreads, uniform PayHeader h, uniform RWStructuredBuffer<int> glob)
{
    for (int i = int(dtid.x); i < n; i += nthreads)
    {
        int v = i == 0 ? h.words : i == 1 ? 1 : 0;
        for (int l = 0; l < h.nl; l++)
            if (i == h.pos[l])
                v = h.val[l];
        pay[i] = v;
    }
    if (dtid.x < 2)
        glob[dtid.x] = 0;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_pay_out_s(uint3 dtid : SV_DispatchThreadID, uniform RWStructuredBuffer<int> host,
    uniform RWStructuredBuffer<int> pay, uniform int n, uniform int nthreads)
{
    for (int i = int(dtid.x); i < n; i += nthreads)
        host[i] = ld_cg(pay, i);
}
