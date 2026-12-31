// The GPU library of MVTools: the C API of mvcuda.h.

#include "mvcuda.h"
#include "mvcuda_internal.h"
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUDA_CHECK(call) \
  do { \
    cudaError_t err_ = (call); \
    if (err_ != cudaSuccess) { \
      fprintf(stderr, "mvcuda: %s failed: %s\n", #call, cudaGetErrorString(err_)); \
      return -2; \
    } \
  } while (0)


// ---- public entry points: dispatch on the sample type (8-bit -> *_8, 9..16 bit -> *_16) ------------------------------

extern "C" int mvcuda_super_host_8(const MvCudaSuperParams *, const void *const[3], const int[3], void *const[]);
extern "C" int mvcuda_super_host_16(const MvCudaSuperParams *, const void *const[3], const int[3], void *const[]);
extern "C" int mvcuda_recalc_host_8(const MvCudaSuperParams *, const MvCudaRecalcParams *, const void *const[3], const int[3],
  const void *const[3], const int[3], const int *, int *);
extern "C" int mvcuda_recalc_host_16(const MvCudaSuperParams *, const MvCudaRecalcParams *, const void *const[3], const int[3],
  const void *const[3], const int[3], const int *, int *);
extern "C" int mvcuda_analyse_host_8(const MvCudaSuperParams *, const MvCudaAnalyseParams *, const void *const[3], const int[3],
  const void *const[3], const int[3], int *, int);
extern "C" int mvcuda_analyse_host_16(const MvCudaSuperParams *, const MvCudaAnalyseParams *, const void *const[3], const int[3],
  const void *const[3], const int[3], int *, int);

extern "C" int mvcuda_super_plane_dims(const MvCudaSuperParams *p, int level, int plane, MvCudaPlaneDims *d)
{
  if (!p || !d || level < 0 || level >= p->levels || plane < 0 || plane > 2)
    return -4;
  mvc::plane_dims(*p, level, plane, *d);
  return 0;
}

extern "C" int mvcuda_super_host(const MvCudaSuperParams *p, const void *const src[3], const int src_pitch_bytes[3],
  void *const out[])
{
  if (!p)
    return -4;
  return p->bits_per_pixel <= 8 ? mvcuda_super_host_8(p, src, src_pitch_bytes, out)
                                : mvcuda_super_host_16(p, src, src_pitch_bytes, out);
}

extern "C" int mvcuda_recalc_host(const MvCudaSuperParams *sp, const MvCudaRecalcParams *rp, const void *const src[3],
  const int src_pitch_bytes[3], const void *const ref[3], const int ref_pitch_bytes[3], const int *old_vectors,
  int *out_vectors)
{
  if (!sp)
    return -4;
  return sp->bits_per_pixel <= 8
    ? mvcuda_recalc_host_8(sp, rp, src, src_pitch_bytes, ref, ref_pitch_bytes, old_vectors, out_vectors)
    : mvcuda_recalc_host_16(sp, rp, src, src_pitch_bytes, ref, ref_pitch_bytes, old_vectors, out_vectors);
}

extern "C" int mvcuda_analyse_host(const MvCudaSuperParams *sp, const MvCudaAnalyseParams *ap, const void *const src[3],
  const int src_pitch_bytes[3], const void *const ref[3], const int ref_pitch_bytes[3], int *payload, int payload_words)
{
  if (!sp)
    return -4;
  return sp->bits_per_pixel <= 8
    ? mvcuda_analyse_host_8(sp, ap, src, src_pitch_bytes, ref, ref_pitch_bytes, payload, payload_words)
    : mvcuda_analyse_host_16(sp, ap, src, src_pitch_bytes, ref, ref_pitch_bytes, payload, payload_words);
}

extern "C" int mvcuda_analyse_token_8(const MvCudaSuperParams *, const MvCudaAnalyseParams *, unsigned long long, unsigned long long, int *, int);
extern "C" int mvcuda_analyse_token_16(const MvCudaSuperParams *, const MvCudaAnalyseParams *, unsigned long long, unsigned long long, int *, int);

extern "C" int mvcuda_analyse_token(const MvCudaSuperParams *sp, const MvCudaAnalyseParams *ap, unsigned long long src_token,
  unsigned long long ref_token, int *payload, int payload_words)
{
  if (!sp)
    return -4;
  return sp->bits_per_pixel <= 8
    ? mvcuda_analyse_token_8(sp, ap, src_token, ref_token, payload, payload_words)
    : mvcuda_analyse_token_16(sp, ap, src_token, ref_token, payload, payload_words);
}


extern "C" int mvcuda_flow_host_8(const MvCudaSuperParams *, const MvCudaFlowParams *, const void *const[3], const int[3],
  const void *const[3], const int[3], const int *, const int *, const int *, const int *, void *const[3], const int[3],
  void *const[]);
extern "C" int mvcuda_flow_host_16(const MvCudaSuperParams *, const MvCudaFlowParams *, const void *const[3], const int[3],
  const void *const[3], const int[3], const int *, const int *, const int *, const int *, void *const[3], const int[3],
  void *const[]);

extern "C" int mvcuda_flow_host(const MvCudaSuperParams *sp, const MvCudaFlowParams *fp, const void *const src_raw[3],
  const int src_pitch_bytes[3], const void *const ref_raw[3], const int ref_pitch_bytes[3], const int *vec_b,
  const int *vec_f, const int *vec_bb, const int *vec_ff, void *const dst[3], const int dst_pitch_bytes[3],
  void *const dbg[MVCUDA_FLOW_DEBUG_SLOTS])
{
  if (!sp)
    return -4;
  return sp->bits_per_pixel <= 8
    ? mvcuda_flow_host_8(sp, fp, src_raw, src_pitch_bytes, ref_raw, ref_pitch_bytes, vec_b, vec_f, vec_bb, vec_ff, dst, dst_pitch_bytes, dbg)
    : mvcuda_flow_host_16(sp, fp, src_raw, src_pitch_bytes, ref_raw, ref_pitch_bytes, vec_b, vec_f, vec_bb, vec_ff, dst, dst_pitch_bytes, dbg);
}

extern "C" int mvcuda_recalc_token_8(const MvCudaSuperParams *, const MvCudaRecalcParams *, unsigned long long, unsigned long long,
  const int *, int *);
extern "C" int mvcuda_recalc_token_16(const MvCudaSuperParams *, const MvCudaRecalcParams *, unsigned long long, unsigned long long,
  const int *, int *);

extern "C" int mvcuda_recalc_token(const MvCudaSuperParams *sp, const MvCudaRecalcParams *rp, unsigned long long src_token,
  unsigned long long ref_token, const int *old_vectors, int *out_vectors)
{
  if (!sp)
    return -4;
  return sp->bits_per_pixel <= 8 ? mvcuda_recalc_token_8(sp, rp, src_token, ref_token, old_vectors, out_vectors)
                                 : mvcuda_recalc_token_16(sp, rp, src_token, ref_token, old_vectors, out_vectors);
}

extern "C" int mvcuda_flow_token_8(const MvCudaSuperParams *, const MvCudaFlowParams *, unsigned long long, unsigned long long,
  const int *, const int *, const int *, const int *, unsigned long long, int, MvCudaTokenHeader *);
extern "C" int mvcuda_flow_token_16(const MvCudaSuperParams *, const MvCudaFlowParams *, unsigned long long, unsigned long long,
  const int *, const int *, const int *, const int *, unsigned long long, int, MvCudaTokenHeader *);

extern "C" int mvcuda_flow_token_host_8(const MvCudaSuperParams *, const MvCudaFlowParams *, unsigned long long, unsigned long long,
  const int *, const int *, const int *, const int *, void *const[3], const int[3]);
extern "C" int mvcuda_flow_token_host_16(const MvCudaSuperParams *, const MvCudaFlowParams *, unsigned long long, unsigned long long,
  const int *, const int *, const int *, const int *, void *const[3], const int[3]);

extern "C" int mvcuda_flow_token_host(const MvCudaSuperParams *sp, const MvCudaFlowParams *fp, unsigned long long left,
  unsigned long long right, const int *vec_b, const int *vec_f, const int *vec_bb, const int *vec_ff, void *const dst[3],
  const int dst_pitch_bytes[3])
{
  if (!sp)
    return -4;
  return sp->bits_per_pixel <= 8 ? mvcuda_flow_token_host_8(sp, fp, left, right, vec_b, vec_f, vec_bb, vec_ff, dst, dst_pitch_bytes)
                                 : mvcuda_flow_token_host_16(sp, fp, left, right, vec_b, vec_f, vec_bb, vec_ff, dst, dst_pitch_bytes);
}

extern "C" int mvcuda_flow_token(const MvCudaSuperParams *sp, const MvCudaFlowParams *fp, unsigned long long left,
  unsigned long long right, const int *vec_b, const int *vec_f, const int *vec_bb, const int *vec_ff, unsigned long long producer,
  int frame, MvCudaTokenHeader *out)
{
  if (!sp)
    return -4;
  return sp->bits_per_pixel <= 8 ? mvcuda_flow_token_8(sp, fp, left, right, vec_b, vec_f, vec_bb, vec_ff, producer, frame, out)
                                 : mvcuda_flow_token_16(sp, fp, left, right, vec_b, vec_f, vec_bb, vec_ff, producer, frame, out);
}
