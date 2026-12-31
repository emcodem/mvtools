// SplatFps on the GPU: the C entries (mvcuda.h) for all stages; the kernels are in mvcuda_splat.inl (picture build),
// mvcuda_splat_me.inl (ME pictures, match errors, local fallback, pair-statistic sums), mvcuda_splat_mo.inl (phase
// correlation, refinement, assignment) and mvcuda_splat_ctx.inl (input / output conversion and the per-filter device
// pipeline), built as an exact and a fast variant (mvcuda_splat_exact.cpp, mvcuda_splat_fast.cpp). The entries pick the variant by p->exact.
#include "mvcuda_internal.h"
#include "mvcuda_splat_ctx.h"

// the host-memory entries of one variant (both namespaces declare the same set)
#define SPLAT_VARIANT_DECLS                                                                                                \
  int build_host(const MvCudaSplatParams &p, const float *P, const float *N, const float *fwdP, const float *bwdN, float d, \
    float *out, int part);                                                                                                 \
  int pyr_reduce_host(const MvCudaSplatParams &p, const float *src, int w, int h, int second, float *dst);               \
  int border_weight_host(const MvCudaSplatParams &p, const float *F, int w, int h, float d, int n_side, float *G);       \
  int blend_error_map_host(const MvCudaSplatParams &p, const float *fwdP, const float *bwdN, float *e);                  \
  int blend_mix_host(const MvCudaSplatParams &p, const float *main, const float *second, const float *e, float *out);    \
  int whole_peak_host(const MvCudaSplatParams &p, const float *Bp, const float *Bc, float *out, float *surface,          \
    int *T_out);                                                                                                           \
  int me_picture_host(const MvCudaSplatParams &p, const float *y, int fir, float *out);                                    \
  int errors_host(const MvCudaSplatParams &p, const float *cur, const float *other, const float *vecs, int n, float *errs); \
  int disorder_weight_host(const MvCudaSplatParams &p, const float *fv, int count, float *ch3);    \
  int phase_pull_host(const MvCudaSplatParams &p, const float *fP, const float *fN, double d, double strength, double *d_adj,  \
    double *info);                                                                                                         \
  int pcorr_host(const MvCudaSplatParams &p, const float *Bp, const float *Bc, float *cands, float *hp, float *glob);    \
  int refine_host(const MvCudaSplatParams &p, const float *cur, const float *other, const float *cands, int n, int neg,  \
    float *out);                                                                                                           \
  int assign_host(const MvCudaSplatParams &p, const float *rf, const float *ef, const float *rb, const float *eb, int n,  \
    const float *bias, float *fwd, float *bwd);                                                                            \
  int fields_host(const MvCudaSplatParams &p, const float *Ap, const float *Ac, const float *An, const float *cand_f,     \
    const float *cand_b, int n, int toward_b, int refine, const float *bias, float *fwd, float *bwd);                      \
  int fields_luma_host(const MvCudaSplatParams &p, const float *yp, const float *yc, const float *yn, float *fwd,          \
    float *bwd, float *ms);

namespace splat_exact
{
  SPLAT_VARIANT_DECLS
}
namespace splat_fast
{
  SPLAT_VARIANT_DECLS
}

extern "C" int mvcuda_splat_build_host(const MvCudaSplatParams *p, const float *P, const float *N, const float *fwd_P,
  const float *bwd_N, float d, float *out)
{
  if (!p || !P || !N || !fwd_P || !bwd_N || !out)
    return -4;
  if (!mvc::use_device())
    return -1;
  return p->exact ? splat_exact::build_host(*p, P, N, fwd_P, bwd_N, d, out, -1)
                  : splat_fast::build_host(*p, P, N, fwd_P, bwd_N, d, out, -1);
}

extern "C" int mvcuda_splat_build_part_host(const MvCudaSplatParams *p, const float *P, const float *N,
  const float *fwd_P, const float *bwd_N, float d, int part, float *out)
{
  if (!p || !P || !N || !fwd_P || !bwd_N || !out || part < 0 || part > 1)
    return -4;
  if (!mvc::use_device())
    return -1;
  return p->exact ? splat_exact::build_host(*p, P, N, fwd_P, bwd_N, d, out, part)
                  : splat_fast::build_host(*p, P, N, fwd_P, bwd_N, d, out, part);
}

#define SPLAT_DISPATCH(fn, ...)                                                                                        \
  if (!p)                                                                                                              \
    return -4;                                                                                                         \
  if (!mvc::use_device())                                                                                              \
    return -1;                                                                                                         \
  return p->exact ? splat_exact::fn(*p, __VA_ARGS__) : splat_fast::fn(*p, __VA_ARGS__);

extern "C" int mvcuda_splat_pyr_reduce_host(const MvCudaSplatParams *p, const float *src, int w, int h, int second,
  float *dst)
{
  if (!src || !dst || w < 1 || h < 1)
    return -4;
  SPLAT_DISPATCH(pyr_reduce_host, src, w, h, second, dst)
}

extern "C" int mvcuda_splat_border_weight_host(const MvCudaSplatParams *p, const float *F, int w, int h, float d,
  int n_side, float *G)
{
  if (!F || !G || w < 1 || h < 1)
    return -4;
  SPLAT_DISPATCH(border_weight_host, F, w, h, d, n_side, G)
}

extern "C" int mvcuda_splat_blend_error_map_host(const MvCudaSplatParams *p, const float *fwd_P, const float *bwd_N,
  float *e)
{
  if (!fwd_P || !bwd_N || !e)
    return -4;
  SPLAT_DISPATCH(blend_error_map_host, fwd_P, bwd_N, e)
}

extern "C" int mvcuda_splat_blend_mix_host(const MvCudaSplatParams *p, const float *main, const float *second,
  const float *e, float *out)
{
  if (!main || !second || !e || !out)
    return -4;
  SPLAT_DISPATCH(blend_mix_host, main, second, e, out)
}

extern "C" int mvcuda_splat_me_picture_host(const MvCudaSplatParams *p, const float *y, int fir, float *out)
{
  SPLAT_DISPATCH(me_picture_host, y, fir, out)
}

extern "C" int mvcuda_splat_errors_host(const MvCudaSplatParams *p, const float *cur, const float *other, const float *vecs,
  int n, float *errs)
{
  SPLAT_DISPATCH(errors_host, cur, other, vecs, n, errs)
}

extern "C" int mvcuda_splat_disorder_weight_host(const MvCudaSplatParams *p, const float *fv, int count, float *ch3)
{
  SPLAT_DISPATCH(disorder_weight_host, fv, count, ch3)
}

extern "C" int mvcuda_splat_phase_pull_host(const MvCudaSplatParams *p, const float *fP, const float *fN, double d, double strength,
  double *d_adj, double *info)
{
  SPLAT_DISPATCH(phase_pull_host, fP, fN, d, strength, d_adj, info)
}

extern "C" int mvcuda_splat_pcorr_host(const MvCudaSplatParams *p, const float *B_prev, const float *B_cur, float *cands,
  float *hp, float *glob)
{
  if (!B_prev || !B_cur || !cands)
    return -4;
  SPLAT_DISPATCH(pcorr_host, B_prev, B_cur, cands, hp, glob)
}

extern "C" int mvcuda_splat_whole_peak_host(const MvCudaSplatParams *p, const float *B_prev, const float *B_cur,
  float *out, float *surface, int *T)
{
  if (!B_prev || !B_cur || !out || !T)
    return -4;
  SPLAT_DISPATCH(whole_peak_host, B_prev, B_cur, out, surface, T)
}

extern "C" int mvcuda_splat_refine_host(const MvCudaSplatParams *p, const float *cur, const float *other, const float *cands,
  int n, int neg, float *out)
{
  if (!cur || !other || !cands || !out || n < 1)
    return -4;
  SPLAT_DISPATCH(refine_host, cur, other, cands, n, neg, out)
}

extern "C" int mvcuda_splat_assign_host(const MvCudaSplatParams *p, const float *rf, const float *ef, const float *rb,
  const float *eb, int n, const float *bias, float *fwd, float *bwd)
{
  if (!rf || !ef || (rb && !eb) || !bias || !fwd || !bwd || n < 1)
    return -4;
  SPLAT_DISPATCH(assign_host, rf, ef, rb, eb, n, bias, fwd, bwd)
}

extern "C" int mvcuda_splat_fields_host(const MvCudaSplatParams *p, const float *A_prev, const float *A_cur, const float *A_next,
  const float *cand_fwd, const float *cand_bwd, int n, int toward_b, int refine, const float *bias, float *fwd, float *bwd)
{
  if (!A_cur || !A_next || !cand_fwd || (A_prev && !cand_bwd) || !bias || !fwd || !bwd || n < 1)
    return -4;
  SPLAT_DISPATCH(fields_host, A_prev, A_cur, A_next, cand_fwd, cand_bwd, n, toward_b, refine, bias, fwd, bwd)
}

extern "C" int mvcuda_splat_fields_luma_host(const MvCudaSplatParams *p, const float *y_prev, const float *y_cur,
  const float *y_next, float *fwd, float *bwd, float *ms)
{
  if (!y_cur || !y_next || !fwd || !bwd)
    return -4;
  SPLAT_DISPATCH(fields_luma_host, y_prev, y_cur, y_next, fwd, bwd, ms)
}

// ---- device pipeline (one context per filter instance)
extern "C" void *mvcuda_splat_ctx_create(const MvCudaSplatParams *p)
{
  if (!p || p->bits < 8 || p->bits > 16 || p->sub_w < 0 || p->sub_w > 1 || p->sub_h < 0 || p->sub_h > p->sub_w ||
      !mvc::use_device())
    return nullptr;
  return p->exact ?splat_exact::ctx_new(*p) : splat_fast::ctx_new(*p);
}

extern "C" void mvcuda_splat_ctx_free(void *ctx)
{
  if (ctx)
  {
    mvc::use_device();
    delete static_cast<SplatCtx *>(ctx);
  }
}

extern "C" int mvcuda_splat_ctx_has_source(void *ctx, int q)
{
  return ctx && static_cast<SplatCtx *>(ctx)->has_source(q) ? 1 : 0;
}

extern "C" int mvcuda_splat_ctx_source(void *ctx, int q, const void *const planes[3], const int pitch_bytes[3])
{
  if (!ctx || !planes || !pitch_bytes)
    return -4;
  if (!mvc::use_device())
    return -1;
  return static_cast<SplatCtx *>(ctx)->source(q, planes, pitch_bytes);
}

extern "C" int mvcuda_splat_ctx_source_token(void *ctx, int q, unsigned long long token)
{
  if (!ctx)
    return -4;
  if (!mvc::use_device())
    return -1;
  return static_cast<SplatCtx *>(ctx)->source_token(q, token);
}

extern "C" int mvcuda_splat_ctx_source_frame(void *ctx, int q, const void *const planes[3], const int pitch_bytes[3],
  unsigned long long producer, int frame, MvCudaTokenHeader *out)
{
  if (!ctx || !planes || !pitch_bytes)
    return -4;
  if (!mvc::use_device())
    return -1;
  return static_cast<SplatCtx *>(ctx)->source_frame(q, planes, pitch_bytes, producer, frame, out);
}

extern "C" int mvcuda_splat_ctx_token_output(void *ctx)
{
  return ctx ? static_cast<SplatCtx *>(ctx)->token_output() : -4;
}

extern "C" int mvcuda_splat_ctx_frame_finish_token(void *ctx, unsigned long long producer, int frame,
  MvCudaTokenHeader *out)
{
  if (!ctx)
    return -4;
  if (!mvc::use_device())
    return -1;
  return static_cast<SplatCtx *>(ctx)->frame_finish_token(producer, frame, out);
}

extern "C" int mvcuda_splat_ctx_frame_token(void *ctx, int p, double d, double strength, unsigned long long producer,
  int frame, MvCudaTokenHeader *out)
{
  if (!ctx)
    return -4;
  if (!mvc::use_device())
    return -1;
  return static_cast<SplatCtx *>(ctx)->frame_token(p, d, strength, producer, frame, out);
}

extern "C" int mvcuda_splat_ctx_frame_start(void *ctx, int p, double d, double strength, double *d_adj)
{
  if (!ctx)
    return -4;
  if (!mvc::use_device())
    return -1;
  return static_cast<SplatCtx *>(ctx)->frame_start(p, d, strength, d_adj);
}

extern "C" int mvcuda_splat_ctx_frame_finish(void *ctx, void *const out[3], const int out_pitch_bytes[3])
{
  if (!ctx || (out && !out_pitch_bytes))
    return -4;
  if (!mvc::use_device())
    return -1;
  return static_cast<SplatCtx *>(ctx)->frame_finish(out, out_pitch_bytes);
}

extern "C" int mvcuda_splat_ctx_external(void *ctx)
{
  if (!ctx)
    return -4;
  static_cast<SplatCtx *>(ctx)->set_external();
  return 0;
}

extern "C" int mvcuda_splat_ctx_has_fields(void *ctx, int c)
{
  return ctx && static_cast<SplatCtx *>(ctx)->has_fields(c) ? 1 : 0;
}

extern "C" int mvcuda_splat_ctx_candidates(void *ctx, int c, const float *fwd, int fwd_pitch_bytes, const float *bwd,
  int bwd_pitch_bytes, int n, int bwd_toward, int refine, const float *bias)
{
  if (!ctx || !fwd || !bias)
    return -4;
  if (!mvc::use_device())
    return -1;
  return static_cast<SplatCtx *>(ctx)->candidates(c, fwd, fwd_pitch_bytes, bwd, bwd_pitch_bytes, n, bwd_toward != 0,
    refine != 0, bias);
}
