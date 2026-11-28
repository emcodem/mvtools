// Host launchers of the Slang MAnalyse helper kernels (Sources/slang/search_aux.slang), see mvcuda_search_slang.h
#include "mvcuda_search_slang.h"

#ifdef MVC_SLANG
#include "mvg.h"
#include "mvc_slang_prelude_search.h"
#include "search_aux_slang.cu"

namespace mvc_slang_search
{
  bool on_search_aux()
  {
    static const bool on = mvg::slang_on("search_aux");
    return on;
  }

  void pay_init(cudaStream_t st, int groups, int *pay, int n, const PayHeaderArg &h, int *glob)
  {
    mvg::Args a;
    a.rw("pay", pay).val("n", n).val("nthreads", groups * 256).val("h", h).rw("glob", glob);
    mvg::dispatch(MVG_KERNEL(k_pay_init_s), dim3(groups), dim3(256), st, a);
  }

  void pay_out(cudaStream_t st, int groups, int *host, int *pay, int n)
  {
    mvg::Args a;
    a.rw("host", host).rw("pay", pay).val("n", n).val("nthreads", groups * 256);
    mvg::dispatch(MVG_KERNEL(k_pay_out_s), dim3(groups), dim3(256), st, a);
  }
}
#else
namespace mvc_slang_search
{
  bool on_search_aux() { return false; }
  void pay_init(cudaStream_t, int, int *, int, const PayHeaderArg &, int *) {}
  void pay_out(cudaStream_t, int, int *, int *, int) {}
}
#endif
