// Launchers of the device helpers of the hardware motion engines written in Slang (Sources/slang/nvhw.slang): the grey
// pictures the optical flow accelerator / the encoder's motion estimation read, the candidate choice per grid cell and
// the per-block vectors in MAnalyse's payload layout. Plain arguments (device pointers, sizes, parameter structs), no
// frame registry: callable from any host code of the GPU library.
//
// Pointers: device pointers of this library; each one must point to the start of its allocation or to a 256-byte
// aligned offset in it (the Vulkan binding rule). Sample planes are of `bps` bytes per sample (1: 8 bit, 2: 9..16 bit).
// Vector cells (flow, fields, sel) are short2 (x, y), vec is (vx, vy, sad) int triples per block.
// MVC_NVHW_TYPES_ONLY (tests): the parameter structs and the test entry only, no CUDA-runtime names.
#pragma once

#ifndef MVC_NVHW_TYPES_ONLY
#include <cuda_runtime.h>
#endif

#include <cstddef>
#include <cstdint>

#include "mvcuda.h"

namespace mvc_nvhw
{
  // the source and reference super planes the block kernels read (integer pel: sub[0]; padded planes of ew samples per
  // row, the picture at (hpad, vpad))
  struct BlkPlanes
  {
    const void *src[3];    // the source's integer-pel planes (chroma unused without chroma)
    const void *ref[3][4]; // the reference's sub-pel planes [plane][sub], sub = (x & (pel-1)) | (y & (pel-1)) << log_pel
  };

  // block geometry of the vector field (the fields of NvofArgs / BlkArgs of the CUDA kernels)
  struct BlkGeo
  {
    int n_blk_x, n_blk_y, bs_x, bs_y, ov_x, ov_y, cw, ch, log_x_uv, log_y_uv;
    int pel, log_pel, ext_w, ext_h;
    int ew[3], hpad[3], vpad[3];
    int has_chroma, chroma_scale;
  };

  // integer-pel planes of a super frame for the encoder kernels
  struct NvPlanes
  {
    const void *p[3];
    int ew[3], hpad[3], vpad[3];
  };

  // k_nv_pic: the grey ME pictures (W x H) of one frame into dst[0..2] (pitch bytes; dst[1], dst[2] only when channels)
  struct PicParams
  {
    NvPlanes s;
    int w, h, W, H, half, channels, shift, log_x_uv, log_y_uv, has_chroma;
    uint8_t *dst[3];
    size_t pitch;
  };

  // k_nv_select: per grid cell the candidate with the lowest cost
  struct SelParams
  {
    NvPlanes src, ref;
    int w, h, cs, s, gw, gh, nfields, nb, lambda, fb_penalty, has_chroma, log_x_uv, log_y_uv, chroma_scale;
    const void *field[4]; // short2 candidate fields (nfields used; the swapped one already negated)
    const void *rev;      // short2, the swapped field as it came, or null
    void *sel;            // short2 out
    int *stats;           // 64 counters (added to) or null
    int eh0, eh1;         // padded rows of the luma / chroma reference planes
  };

  // k_nv_blocks: the cells' extra parameters (cell size in ME pixels, scale s 1 or 2, grid size) + the chosen field
  struct NvCellParams
  {
    int cs, s, gw, gh;
    const void *sel; // short2, gw x gh
  };
}

#ifndef MVC_NVHW_TYPES_ONLY
namespace mvc_slang_nvhw
{
  // 8-bit grayscale of the luma: src the padded plane (ew, hpad, vpad), w x h picture, shift = bits - 8 (rounded),
  // dst w x h bytes at dpitch
  cudaError_t of_gray(const void *src, int bps, int ew, int hpad, int vpad, int w, int h, int shift, uint8_t *dst,
    size_t dpitch, cudaStream_t st);
  // the optical flow's 1/32-pixel short2 cells (gw x gh, flow_pitch bytes, a multiple of 4; grid pixels per cell)
  // -> vec (3 ints per block)
  cudaError_t of_blocks(const mvc_nvhw::BlkGeo &g, const mvc_nvhw::BlkPlanes &pl, int bps, const void *flow,
    size_t flow_pitch, int gw, int gh, int grid, int *vec, cudaStream_t st);
  cudaError_t nv_pic(const mvc_nvhw::PicParams &p, int bps, cudaStream_t st);
  cudaError_t nv_select(const mvc_nvhw::SelParams &p, int bps, cudaStream_t st);
  cudaError_t nv_blocks(const mvc_nvhw::BlkGeo &g, const mvc_nvhw::BlkPlanes &pl, const mvc_nvhw::NvCellParams &c,
    int bps, int *vec, cudaStream_t st);
}
#endif

// Test entry (tests only): one kernel on host memory. kernel 0 of_gray, 1 of_blocks, 2 nv_pic, 3 nv_select,
// 4 nv_blocks; prm: MvcNvhwTestGray, MvcNvhwTestOfBlocks, PicParams, SelParams, MvcNvhwTestNvBlocks; every pointer in it is a host pointer
// that must be listed in bufs (n_bufs entries; out != 0: read back after the kernel). All buffers are uploaded first.
struct MvcNvhwTestBuf
{
  void *host;
  size_t bytes;
  int out;
};
struct MvcNvhwTestGray
{
  const void *src;
  int ew, hpad, vpad, w, h, shift;
  uint8_t *dst;
  size_t dpitch;
};
struct MvcNvhwTestOfBlocks
{
  mvc_nvhw::BlkGeo g;
  mvc_nvhw::BlkPlanes pl;
  const void *flow;
  size_t flow_pitch;
  int gw, gh, grid;
  int *vec;
};
struct MvcNvhwTestNvBlocks
{
  mvc_nvhw::BlkGeo g;
  mvc_nvhw::BlkPlanes pl;
  mvc_nvhw::NvCellParams c;
  int *vec;
};
extern "C" MVCUDA_API int mvcuda_nvhw_test_host(int kernel, const void *prm, int bps, MvcNvhwTestBuf *bufs, int n_bufs);
