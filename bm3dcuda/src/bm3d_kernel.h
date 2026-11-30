#pragma once
// The BM3D kernel of VapourSynth-BM3DCUDA (bm3d_kernel.cu), one launch on `stream` (a cudaStream_t).
// res: [(chroma ? 3 : 1)][2 * radius + 1][2][height][stride] floats, zeroed by the caller; the kernel adds the weighted
//      estimates (index 0) and the weights (index 1) of every block of the centre frame's groups.
// src: [(final_ ? 2 : 1)][(chroma ? 3 : 1)][2 * radius + 1][height][stride] floats: the frames centre - radius ..
//      centre + radius (the reference clip's frames after them when final_).
// sigma etc. as the upstream filter passes them (sigma already scaled). Returns 0 or -2 (launch error).
int bm3d_launch(void* stream, float* res, const float* src, int width, int height, int stride, float sigma,
                int block_step, int bm_range, int radius, int ps_num, int ps_range, bool chroma, float sigma_u,
                float sigma_v, bool final_, float extractor) noexcept;
