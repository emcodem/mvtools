// Launchers of the FixedDeint search kernels written in Slang (Sources/slang/fdis.slang), called by mvcuda_fdi.cu.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>

namespace mvc_fdis
{
  // the Slang struct FdisArgs (16 bytes)
  struct FdisArgs
  {
    int w, h, dbg, dstride;  // dstride: ints per direction in the level buffer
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
  // (device buffers, 8-bit, w * h bytes padded to words); pyr: pyr_bytes, sr: w * h bytes, hp: hp_bytes (the half-sample
  // phase planes of sr that sad reads)
  void sc(const unsigned char *const y[5], unsigned char *pyr, unsigned char *sr, unsigned char *hp, const FdisArgs &a,
    cudaStream_t st);
  size_t hp_bytes(int w, int h);

  // pyramids of frames n - 1, n, n + 1 (pn, pc, pp); tb = backward field of frame n - 1 (int2 per block, quarter-pel);
  // tgt = projection winners (one int per block); fs4 = exhaustive level 4 vectors, [direction][node] int2; glob = global
  // vectors, [direction] int2; l4 = level 4 fields after each of the two iterations, [direction][iteration][node] int2
  void proj(const int *tb, int *tgt, const FdisArgs &a, cudaStream_t st);
  void fs(const int *tb, const int *tgt, const unsigned char *pn, const unsigned char *pc, const unsigned char *pp, int *fs4,
    const FdisArgs &a, cudaStream_t st);
  void l4(const int *tb, const int *tgt, const unsigned char *pn, const unsigned char *pc, const unsigned char *pp,
    const int *fs4, int *glob, int *l4, const FdisArgs &a, cudaStream_t st);

  // one iteration of a level 3 .. 0 (the Slang struct FdisItArgs, 32 bytes); offsets in ints inside a direction's part
  struct FdisItArgs
  {
    int lev, it, lit, off_out, off_in, off_par, pad0, pad1;
  };

  // node count per axis of a block axis of b blocks at level lev (levels >= 2 on a grid, 1 and 0 one per block)
  inline int nodes(int b, int lev)
  {
    const int t = lev >= 2 ? 1 << lev : 1, o = t / 2 > 1 ? t / 2 - 1 : 0;
    return (b - 1 - o) / t + 1;
  }

  // one iteration; lv = level buffer (per direction: level 4 fields after both iterations, then levels 3 .. 0 after each
  // iteration), glob = global vectors
  void it(const int *tb, const int *tgt, const unsigned char *pn, const unsigned char *pc, const unsigned char *pp,
    const int *glob, int *lv, const FdisArgs &a, const FdisItArgs &b, cudaStream_t st);

  // vectors with SAD for the output passes: vv = (direction, block, 3) ints (vx, vy in half samples, SAD), cnt[2] = blocks
  // with SAD > 720 per direction (zeroed here); srm / src / srp = measuring clips of frames n - 1, n, n + 1, hm / hpl = the
  // phase planes of srm / srp (sc); the level 0
  // field is at b.off_in inside a direction's part of lv
  void sad(const unsigned char *srm, const unsigned char *src, const unsigned char *srp, const unsigned char *hm,
    const unsigned char *hpl, const int *lv, int *vv, int *cnt, const FdisArgs &a, const FdisItArgs &b, cudaStream_t st);
}
