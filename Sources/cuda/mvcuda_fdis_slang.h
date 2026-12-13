// Launchers of the FixedDeint search kernels written in Slang (Sources/slang/fdis.slang), called by mvcuda_fdi.cu.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>

namespace mvc_fdis
{
  // the Slang struct FdisArgs (16 bytes)
  struct FdisArgs
  {
    int w, h, dbg, pad;
    int bx, by;    // block grid of the vector fields
    int n4x, n4y;  // node grid of the coarsest level
  };

  // node count per axis of a block axis of b blocks at level 4 (stride 16, first node at block 7)
  inline int nodes4(int b) { return (b - 1 - 7) / 16 + 1; }

  // plane `lev` (0 .. 4) of the pyramid buffer of one frame: offset in 16-bit samples, size; rows are padded to an even
  // number of samples, levels follow each other
  void level(int w, int h, int lev, size_t &off, int &pw, int &ph);
  size_t pyr_bytes(int w, int h);

  // search clip + pyramid + measuring-clip placeholder of one frame from the luma planes of the frames n-2 .. n+2
  // (device buffers, 8-bit, w * h bytes padded to words); pyr: pyr_bytes, sr: w * h bytes
  void sc(const unsigned char *const y[5], unsigned char *pyr, unsigned char *sr, const FdisArgs &a, cudaStream_t st);

  // pyramids of frames n - 1, n, n + 1 (pn, pc, pp); tb = backward field of frame n - 1 (int2 per block, quarter-pel);
  // tgt = projection winners (one int per block); fs4 = exhaustive level 4 vectors, [direction][node] int2; glob = global
  // vectors, [direction] int2; l4 = level 4 fields after each of the two iterations, [direction][iteration][node] int2
  void proj(const int *tb, int *tgt, const FdisArgs &a, cudaStream_t st);
  void fs(const int *tb, const int *tgt, const unsigned char *pn, const unsigned char *pc, const unsigned char *pp, int *fs4,
    const FdisArgs &a, cudaStream_t st);
  void l4(const int *tb, const int *tgt, const unsigned char *pn, const unsigned char *pc, const unsigned char *pp,
    const int *fs4, int *glob, int *l4, const FdisArgs &a, cudaStream_t st);
}
