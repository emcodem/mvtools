// Host launcher of the Slang row copy kernels (Sources/slang/fields.slang), written against the mvg launch layer
#include <cuda_runtime.h>

#include <cstdint>

#include "mvg.h"
#include "mvcuda_fields_slang.h"

namespace mvc_slang_fd
{
  void rows(void *dst, const void *a, const void *b, const FdCopy (&c)[6], int n, cudaStream_t st)
  {
    int bytes = 0, rows = 0, odd = 0;
    for (int k = 0; k < n; k++)
    {
      odd |= (c[k].d | c[k].s | c[k].dstep | c[k].sstep | c[k].bytes) & 3;
      bytes = c[k].bytes > bytes ? c[k].bytes : bytes;
      rows = c[k].rows > rows ? c[k].rows : rows;
    }
    const int group = 128 * 16; // bytes of a row per group, in both kernels
    const dim3 grid((bytes + group - 1) / group, rows, n);
    mvg::Args args;
    if (odd)
      args.ro("a", (const uint8_t *)a).ro("b", (const uint8_t *)b).rw("d", (uint8_t *)dst).val("c", c);
    else
      args.ro("a", (const unsigned *)a).ro("b", (const unsigned *)b).rw("d", (unsigned *)dst).val("c", c);
    mvg::dispatch(odd ? MVG_KERNEL(k_fd_bytes) : MVG_KERNEL(k_fd_words), grid, dim3(128), st, args);
  }
}
