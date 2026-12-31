// Row copies between device frames for mvcuda_frame_fields (AviSynth+ SeparateFields / Weave; launched by
// Sources/cuda/mvcuda_fields_slang.cpp): one dispatch per output frame, one layer (z) per plane and source frame.
// k_fd_words: every offset, step and row size is a multiple of 4; k_fd_bytes: any (odd widths).

import mvc_common;
import mvc_pipe;

// in bytes; 6 x 32 bytes (PARAM_ARRAY_MIN in mvc_pipe.slang)
struct FdCopy
{
    int d, s;         // first row in the destination / source buffer
    int dstep, sstep; // from one copied row to the next
    int bytes, rows;
    int from;         // source buffer: 0 a, 1 b
    int pad;
};

[shader("compute")] [numthreads(128, 1, 1)]
void k_fd_words(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RoBuf<uint> a, uniform RoBuf<uint> b,
    uniform RwBuf<uint> d, uniform FdCopy c[6])
{
    const FdCopy q = c[gid.z];
    const int x0 = (int(gid.x) * 128 + int(tid.x)) * 4, y = int(gid.y), words = q.bytes >> 2;
    if (x0 >= words || y >= q.rows)
        return;
    const int si = ((q.s + y * q.sstep) >> 2) + x0, di = ((q.d + y * q.dstep) >> 2) + x0;
    [ForceUnroll]
    for (int k = 0; k < 4; k++)
        if (x0 + k < words)
            d[di + k] = q.from != 0 ? b[si + k] : a[si + k];
}

[shader("compute")] [numthreads(128, 1, 1)]
void k_fd_bytes(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RoBuf<uint8_t> a,
    uniform RoBuf<uint8_t> b, uniform RwBuf<uint8_t> d, uniform FdCopy c[6])
{
    const FdCopy q = c[gid.z];
    const int x0 = (int(gid.x) * 128 + int(tid.x)) * 16, y = int(gid.y);
    if (x0 >= q.bytes || y >= q.rows)
        return;
    const int si = q.s + y * q.sstep + x0, di = q.d + y * q.dstep + x0;
    for (int k = 0; k < min(16, q.bytes - x0); k++)
        d[di + k] = q.from != 0 ? b[si + k] : a[si + k];
}
