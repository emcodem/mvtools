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
  };

  // plane `lev` (0 .. 4) of the pyramid buffer of one frame: offset in 16-bit samples, size; rows are padded to an even
  // number of samples, levels follow each other
  void level(int w, int h, int lev, size_t &off, int &pw, int &ph);
  size_t pyr_bytes(int w, int h);

  // search clip + pyramid + measuring-clip placeholder of one frame from the luma planes of the frames n-2 .. n+2
  // (device buffers, 8-bit, w * h bytes padded to words); pyr: pyr_bytes, sr: w * h bytes
  void sc(const unsigned char *const y[5], unsigned char *pyr, unsigned char *sr, const FdisArgs &a, cudaStream_t st);
}
