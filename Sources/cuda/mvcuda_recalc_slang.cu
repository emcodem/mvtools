// Host launcher of the Slang MRecalculate kernels (Sources/slang/search_recalc.slang), see mvcuda_search_slang.h
#include "mvcuda_search_slang.h"

#include <cstdint>

#ifdef MVC_SLANG
#include "mvg.h"
#include "search_recalc_slang.cu"

namespace mvc_slang_search
{
  bool on_recalc()
  {
    static const bool on = mvg::slang_on("recalc");
    return on;
  }

  // the entry point's buffer array parameter (refs): one kernel parameter holding the 48 buffers in order
  template <class P> struct RefTable { const P *p[48]; };

  template <class P>
  static void recalc_t(const mvg::Kernel &k, int groups, cudaStream_t st, const RecalcArgs &ra, const void *const src[3],
    const void *const refs[48], const int *old_vec, int *out)
  {
    static_assert(sizeof(RecalcArgs) == 38 * sizeof(int), "RecalcArgs must match the Slang struct");
    RefTable<P> t;
    for (int i = 0; i < 48; i++)
      t.p[i] = (const P *)refs[i];
    mvg::Args a;
    a.val("a", ra).ro("src0", (const P *)src[0]).ro("src1", (const P *)src[1]).ro("src2", (const P *)src[2])
      .val("refs", t).ro("old_vec", old_vec).rw("outv", out);
    mvg::dispatch(k, dim3(groups), dim3(128), st, a);
  }

  void recalc(int bytes, int groups, cudaStream_t st, const RecalcArgs &a, const void *const src[3],
    const void *const refs[48], const int *old_vec, int *out)
  {
    if (bytes == 1)
      recalc_t<uint8_t>(MVG_KERNEL(k_recalc_u8), groups, st, a, src, refs, old_vec, out);
    else
      recalc_t<uint16_t>(MVG_KERNEL(k_recalc_u16), groups, st, a, src, refs, old_vec, out);
  }
}
#else
namespace mvc_slang_search
{
  bool on_recalc() { return false; }
  void recalc(int, int, cudaStream_t, const RecalcArgs &, const void *const[3], const void *const[48], const int *,
    int *) {}
}
#endif
