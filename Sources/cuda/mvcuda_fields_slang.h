// Launcher of the row copy kernels written in Slang (Sources/slang/fields.slang, compiled to SPIR-V at build time).
#pragma once

#include <cuda_runtime.h>

namespace mvc_slang_fd
{
  // the Slang struct FdCopy (32 bytes): rows of bytes bytes from offset s of buffer a / b (from) to offset d of dst
  struct FdCopy { int d, s, dstep, sstep, bytes, rows, from, pad; };

  // the n <= 6 copies of c as one dispatch on stream st
  void rows(void *dst, const void *a, const void *b, const FdCopy (&c)[6], int n, cudaStream_t st);
}
