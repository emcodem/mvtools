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

  template <class P>
  static void recalc_t(const mvg::Kernel &k, int groups, cudaStream_t st, const RecalcArgs &ra, const void *const src[3],
    const void *const refs[48], const int *old_vec, int *out)
  {
    static_assert(sizeof(RecalcArgs) == 38 * sizeof(int), "RecalcArgs must match the Slang struct");
    // refs: the 48 sub-pel planes as one buffer table (Slang RefPlanes<T>)
    mvg::BufTab<P, 48> t = {};
    t.n = 48;
    for (int i = 0; i < 48; i++)
      t.p[i] = (const P *)(refs[i] ? refs[i] : refs[0]); // (unused entries: a valid buffer on every backend)
    mvg::Args a;
    // the source planes Y, U, V as one table (luma only: U, V repeat Y, never read)
    const P *sp[3] = { (const P *)src[0], (const P *)(src[1] ? src[1] : src[0]), (const P *)(src[2] ? src[2] : src[0]) };
    a.val("a", ra).tab<3>("src", sp, 3).tab("refs", t).ro("old_vec", old_vec).rw("outv", out);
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
