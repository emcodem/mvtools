// Host launcher of the Slang MAnalyse slice search (Sources/slang/search_fix.slang), see mvcuda_search_slang.h
#include "mvcuda_search_slang.h"

#include <cstdint>

#ifdef MVC_SLANG
#include "mvg.h"
#include "mvc_slang_prelude_search.h"
#include "search_fix_slang.cu"

namespace mvc_slang_search
{
  bool on_search()
  {
    static const bool on = mvg::slang_on("search");
    return on;
  }

  // the Slang structs RefTab32 / RefTab64: a plain field, then the 16 buffers in order
  template <class P> struct Table16 { int n; const P *p[16]; };

  void search_fix16(int bytes, bool wf, cudaStream_t st, const FixArgs &fa, const void *src0, const void *const refs[16], int *pay,
    int *glob, int *freq)
  {
    static_assert(sizeof(FixArgs) == 39 * sizeof(int), "FixArgs must match the Slang struct");
    Table16<unsigned> t32 = {};
    Table16<uint2> t64 = {};
    t32.n = t64.n = 16;
    for (int i = 0; i < 16; i++)
    {
      t32.p[i] = (const unsigned *)refs[i];
      t64.p[i] = (const uint2 *)refs[i];
    }
    mvg::Args a;
    a.val("a", fa);
    if (bytes == 1)
      a.ro("src0", (const uint8_t *)src0);
    else
      a.ro("src0", (const uint16_t *)src0);
    a.ro("src0w", (const unsigned *)src0).val("rw32", t32).val("rw64", t64).rw("pay", pay).rw("glob", glob)
      .rw("freq", freq);
    const mvg::Kernel k = wf ? (bytes == 1 ? MVG_KERNEL(k_sfix16w_u8) : MVG_KERNEL(k_sfix16w_u16))
                             : (bytes == 1 ? MVG_KERNEL(k_sfix16_u8) : MVG_KERNEL(k_sfix16_u16));
    mvg::dispatch(k, dim3(fa.n_slices), dim3(256), st, a);
  }
}
#else
namespace mvc_slang_search
{
  bool on_search() { return false; }
  void search_fix16(int, bool, cudaStream_t, const FixArgs &, const void *, const void *const[16], int *, int *, int *) {}
}
#endif
