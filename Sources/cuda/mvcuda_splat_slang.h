// Launchers of the SplatFps kernels written in Slang (compiled to CUDA at build time): the fast variant's hot kernels
// (Sources/slang/splat_hot.slang, namespace mvc_slang), the other kernels of the variants (Sources/slang/splat_fast.slang,
// splat_exact.slang: namespaces mvc_slang_f and mvc_slang_x, one launcher per kernel) and the phase correlation
// (Sources/slang/splat_pcorr.slang, mvc_slang_pc).
#pragma once

#include <cuda_runtime.h>

#include "mvcuda_slang_table.h"

#include <cstddef>

namespace mvc_slang
{
  // true when k_splat runs (adding the in-place parts too); CUDA: when it accumulates with float4 atomics (interleaved
  // cells), decided by the PTX version of the code the driver runs (compute capability 9.0+), which can be older than
  // the device (PTX JIT-compiled for a newer GPU); else k_splat_s and k_inplace (planes). Vulkan: always (planes)
  bool vec_acc();
  // reports a launch a launcher refused (arguments outside its entry points) as a CUDA error of the calling thread, so
  // the caller's next cudaGetLastError / cudaPeekAtLastError fails; what: the launch, for the message on stderr
  void refused(const char *what);

  // the scalar part of a level field
  struct Field { const float *G; int gw, gh, stride, sh; float still; };
  // a candidate set: per-pixel planes (v: 2 planes per candidate; tab null), or the phase-correlation set looked up
  // through the block-to-pixel map tab (v: the global vectors, 2 floats each, then the block vectors; nbc block
  // candidates)
  struct Cands { const float *v; const int *tab; int nbc; };

  // the colour skip of a splat pass (field by field the Slang struct ColSkip): bit 0: none, else the build's bit in
  // the map of k_blend_unused (mw x mh ME cells, scale 1 << sh)
  struct ColSkip { int bit, sh, mw, mh; };
  // plane layout only: wgt false: without the weight plane; cs 1: chroma planes of the even columns; sk.bit != 0:
  // no colour where the map unused says the mix does not take this build
  void splat(dim3 g, dim3 b, cudaStream_t st, const float *P, const float *N, int w, int h, Field fp, Field fn,
    float *acc, bool wgt, int cs, const unsigned *unused, ColSkip sk, const float *Pc, const float *Nc, int cw,
    int ch);
  // Duplicate candidates of a looked-up set: the table of first copies, REP_INTS ints per refinement strip (REP_W x
  // REP_H ME pixels, row-major): entry c = the lowest candidate with the vectors of c over the strip + apron (lead_x,
  // lead_y: more to the left and to the top). A strip of a copy is not refined; the readers of the refined planes
  // take the plane of the first copy there.
  constexpr int REP_W = 32, REP_H = 64, REP_INTS = 32;
  // the kernel covers strip + apron + lead up to this many pixels per axis
  constexpr int REP_SPAN = 128;
  constexpr int REP_THREADS = 256; // of k_cand_rep
  inline size_t cand_rep_ints(int w, int h) { return (size_t)((w + REP_W - 1) / REP_W) * ((h + REP_H - 1) / REP_H) * REP_INTS; }
  bool cand_rep_fits(); // false: the device has too little shared memory for it (every strip is refined then)
  void cand_rep(cudaStream_t st, Cands c, int n, int w, int h, int apron, int lead_x, int lead_y, int *rep);
  constexpr int BOXS_H_SEG = 7; // columns per thread of the horizontal sliding box sum (k_boxs_h_*)
  // rep: the table (copies are left out), or null
  void refine_strip7(dim3 g, dim3 b, cudaStream_t st, const float *cur, const float *vecs, const float *d,
    const float *err, int w, int h, int neg, float eps, float wscale, const int *rep, float *out);
  // repf, repb: the table of each side, or null where that side's planes are all valid
  void assign(dim3 g, dim3 b, cudaStream_t st, const float *rf, const float *ef, const float *rb, const float *eb, int n,
    int w, int h, const float *bias32, float lam, float thresh, float ratio, float lenc, const int *repf,
    const int *repb, float *fwd, float *bwd);
  // false: the row (w + size - 1 floats) does not fit any entry point (more than 12288)
  bool boxs_h(cudaStream_t st, const float *in, int w, int h, int planes, int size, int average, float max_val, const int *rep,
    float *out);

  // plain argument structs (field by field the Slang structs of mvc_splat_kernels.slang)
  struct RTaps { float d0, d1, d2, d3; };
  struct PrepArgs { int xb, yb; float err_scale, min_w, gain; int edge; float edge_margin; };
  struct BlendArgs { int sc, off_x, off_y; float elo, einv; };
  struct LfArgs { float strength, dead, range, elo, erange, egain; };
  struct CodeFmt { int W, H, cw, ch, bits, sub_w, sub_h, centre; };
}

// the launchers of one variant (nullable buffers: null = absent); false: refused (arguments outside the entry points)
#define MVC_SLANG_SPLAT_DECLS                                                                                          \
  void pad(dim3 g, dim3 b, cudaStream_t st, const float *src, int W, int H, float *dst, int GW, int GH, int px,      \
    int py);                                                                                                           \
  void reduce(int planes, cudaStream_t st, const float *src, int w, int h, float *dst, int ow, int oh,              \
    mvc_slang::RTaps D, float *dst2, mvc_slang::RTaps D2, float *band = nullptr, float *band2 = nullptr);            \
  void band(dim3 g, dim3 b, cudaStream_t st, const float *low, int w, int h, const float *low1, int lw, int lh,     \
    float *band);                                                                                                      \
  void band2(dim3 g, dim3 b, cudaStream_t st, const float *low, int w, int h, const float *low1, const float *low1b, \
    int lw, int lh, float *band, float *bandb);                                                                        \
  void splat_prep(dim3 g, dim3 b, cudaStream_t st, const float *F, int mw, int mh, float d, int n_side,            \
    mvc_slang::PrepArgs a, float *G);                                                                                  \
  void field_reduce2(dim3 g, dim3 b, cudaStream_t st, const float *F, int w, int h, float *o, int ow, int oh);    \
  void assign(dim3 g, dim3 b, cudaStream_t st, const float *rf, const float *ef, const float *rb, const float *eb,   \
    int n, int w, int h, const float *bias32, float lam, float thresh, float ratio, float lenc, float *fwd,          \
    float *bwd); /* exact variant */                                                                                   \
  void inplace(dim3 g, dim3 b, cudaStream_t st, const float *P, const float *N, int w, int h, mvc_slang::Field fp,  \
    mvc_slang::Field fn, float *acc);                                                                                  \
  void splat_s(dim3 g, dim3 b, cudaStream_t st, const float *P, const float *N, int w, int h, mvc_slang::Field fp,  \
    mvc_slang::Field fn, float *acc);                                                                                  \
  void keys(dim3 g, dim3 b, cudaStream_t st, const float *pic, int w, int h, mvc_slang::Field f, int corner,        \
    unsigned none, unsigned *key, unsigned *idx);                                                                      \
  size_t sort_cells_words(size_t n, size_t ncells); /* exact variant: temporary words of sort_cells */              \
  void sort_cells(cudaStream_t st, const unsigned *key, int n, unsigned none, unsigned *tmp, unsigned *key_out,      \
    unsigned *idx_out);                                                                                                \
  void ordered(dim3 g, dim3 b, cudaStream_t st, const float *pic, int w, int h, mvc_slang::Field f, int corner,     \
    unsigned none, const unsigned *key, const unsigned *idx, float *acc);                                              \
  void norm(dim3 g, dim3 b, cudaStream_t st, const float *acc, const float *accw, int vec, const float *P,         \
    const float *N, int w, int h, float d, const float *coarser, int cw, int ch, int clamp, float hole, float *out,   \
    int ow, int oh, int ox, int oy, const float *Pc = nullptr, const float *Nc = nullptr);                            \
  void norm_mix(dim3 g, dim3 b, cudaStream_t st, const float *acc, const float *P, const float *N,                  \
    const float *coarser, const float *acc2, const float *P2, const float *N2, const float *coarser2, int vec, int w, \
    int h, float d, int cw, int ch, float hole, float *out, int ow, int oh, int ox, int oy, const float *e, int mw,  \
    int mh, mvc_slang::BlendArgs a, void *codes, mvc_slang::CodeFmt f, int code_planes, int cs, const float *Pc,    \
    const float *Nc, const float *Pc2, const float *Nc2);                                                              \
  void blend_err(dim3 g, dim3 b, cudaStream_t st, const float *fP, const float *fN, int mw, int mh, float *e);     \
  void blend_unused(dim3 g, dim3 b, cudaStream_t st, const float *e, int mw, int mh, mvc_slang::BlendArgs a,        \
    unsigned *unused); /* fast variant */                                                                              \
  void blend_mix(dim3 g, dim3 b, cudaStream_t st, float *main, const float *second, int W, int H, const float *e,   \
    int mw, int mh, mvc_slang::BlendArgs a);                                                                           \
  bool me_h(dim3 g, dim3 b, cudaStream_t st, const float *y, int W, int H, const float *taps, int tn, float *out,   \
    int mw, int px, int sc);                                                                                           \
  bool me_h_codes(dim3 g, dim3 b, cudaStream_t st, const void *codes, int bits, int W, int H, const float *taps,     \
    int tn, float *out, int mw, int px, int sc);                                                                       \
  bool me_v(dim3 g, dim3 b, cudaStream_t st, const float *in, int mw, int H, const float *taps, int tn, float *out, \
    int mh, int py, int sc);                                                                                           \
  void absdfd(dim3 g, dim3 b, cudaStream_t st, const float *cur, const float *other, int w, int h,                  \
    const float *vecs, int n, const int *rep, float *out);                                                             \
  void box_v(dim3 g, dim3 b, cudaStream_t st, const float *in, int w, int h, int size, int take_abs, float *out);  \
  void box_h(dim3 g, dim3 b, cudaStream_t st, const float *in, int w, int h, int size, int average, float max_val,  \
    float *out);                                                                                                       \
  void boxs_v(dim3 g, dim3 b, cudaStream_t st, const float *in, int w, int h, int size, int take_abs, const int *rep, float *out); \
  void oppmin(dim3 g, dim3 b, cudaStream_t st, const float *e, int w, int h, int nplanes, float wq, int D, int mode, const int *rep, \
    float *out);                                                                                                       \
  void g3(dim3 g, dim3 b, cudaStream_t st, const float *in, int w, int h, int horizontal, float h0, float h1,       \
    float *out);                                                                                                       \
  void lf_d(dim3 g, dim3 b, cudaStream_t st, const float *v, const float *sm, int w, int h, mvc_slang::LfArgs a,   \
    const float *e0, const float *e1, float *out);                                                                     \
  /* vout: the candidates as planes when vecs is looked up (2 np n floats), else unused */                        \
  void dfd(dim3 g, dim3 b, cudaStream_t st, const float *cur, const float *other, int w, int h,                    \
    mvc_slang::Cands vecs, int n, float s, const int *rep, float *d, float *vout);                                                     \
  void terms(dim3 g, dim3 b, cudaStream_t st, const float *cur, const float *vecs, const float *d, const float *err, \
    int w, int h, int neg, float eps, float wscale, float *T);                                                         \
  void solve(dim3 g, dim3 b, cudaStream_t st, const float *Bs, int w, int h, float *out);                          \
  void tf_rows(dim3 g, dim3 b, cudaStream_t st, const float *fP, const float *fN, int W, int H, int x0, int x1,      \
    int y0, int y1, float cap, double *rows);                                                                          \
  bool refine_fused(dim3 g, dim3 b, cudaStream_t st, const float *cur, const float *vecs, const float *d,            \
    const float *err, int w, int h, int neg, float eps, float wscale, int r, float *out); /* fast variant only */      \
  void neg(dim3 g, dim3 b, cudaStream_t st, const float *in, size_t n, float *out);                                \
  void s0(dim3 g, dim3 b, cudaStream_t st, bool u16, const void *codes, mvc_slang::CodeFmt f, float *pad, int GW,     \
    int GH, int px, int py);                                                                                           \
  void pad_border(dim3 g, dim3 b, cudaStream_t st, float *pad, int GW, int GH, int px, int py, int W, int H);      \
  void s11(dim3 g, dim3 b, cudaStream_t st, bool u16, const float *in, mvc_slang::CodeFmt f, int c0, void *codes);

namespace mvc_slang_f
{
  MVC_SLANG_SPLAT_DECLS
}
namespace mvc_slang_x
{
  MVC_SLANG_SPLAT_DECLS
}

// the phase-correlation kernels (Sources/slang/splat_pcorr.slang), used by both variants (complex buffers as void *,
// fftp::Plan as 34 ints); false: refused (arguments outside the entry points) or not launched. Element offsets (npo,
// nco, rco, vo, ho, g2o) for sub-ranges that are not 256-byte aligned.
namespace mvc_slang_pc
{
  bool sepfir(dim3 g, dim3 b, cudaStream_t st, const float *in, int w, int h, const float *taps, int tn, int vertical,
    float *out);
  bool sub(dim3 g, dim3 b, cudaStream_t st, const float *x, const float *y, size_t n, float *out);
  bool fft(dim3 g, dim3 b, cudaStream_t st, bool fwd, void *x, int S, int cols, int L, const void *plan, const void *tw,
    float fct);
  bool mean(dim3 g, dim3 b, cudaStream_t st, const float *pic, int pw, int S, int fx, int fy, int nx, const float *win,
    float sw, float *mean);
  bool fill(dim3 g, dim3 b, cudaStream_t st, const float *pic, int pw, int S, int fx, int fy, int nx, int nb,
    const float *win, const float *mean, void *out);
  bool unpack(dim3 g, dim3 b, cudaStream_t st, const void *Z, int S, int nb, size_t n, float *R, float *I);
  bool median(dim3 g, dim3 b, cudaStream_t st, const float *R, const float *I, int S, float *N);
  bool cross(dim3 g, dim3 b, cudaStream_t st, const float *Rp, const float *Ip, const float *Np, int npo,
    const float *Rc, const float *Ic, const float *Nc, int nco, int rco, int S, int nb, size_t n, float k2, void *X);
  bool split(dim3 g, dim3 b, cudaStream_t st, const void *X, int S, int nb, size_t n, float *surf);
  bool peaks_part(dim3 g, dim3 b, cudaStream_t st, int K, const float *C, int S, void *part);
  bool peaks_merge(dim3 g, dim3 b, cudaStream_t st, int K, const void *part, int nchunk, int S, int npk, int nb,
    float ratio, float *vec, int vo, float *h0, int ho);
  // the device copy of a block-to-pixel map (89 ints) with its flag word for nbc block candidates; null: refused
  const int *cand_table(const void *b2p, size_t b2p_bytes, int nbc);
  bool cands(dim3 g, dim3 b, cudaStream_t st, const float *bv, const void *b2p, size_t b2p_bytes, int nbc,
    const float *glob, const float *glob2, int g2o, int w, int h, float *cands);
  bool wp_rows(dim3 g, dim3 b, cudaStream_t st, const float *x, const float *y, int W, int H, const float *wx,
    const float *wy, float *rows);
  bool wp_mean_fin(dim3 g, dim3 b, cudaStream_t st, const float *rows, int H, float *mean);
  bool wpm_init(dim3 g, dim3 b, cudaStream_t st, unsigned *state, unsigned *ghist, size_t SS);
  bool wpm_hist(dim3 g, dim3 b, cudaStream_t st, const float *R, const float *I, size_t SS, int shift, unsigned mask,
    const unsigned *state, unsigned *ghist);
  bool wpm_select(dim3 g, dim3 b, cudaStream_t st, unsigned *ghist, int shift, unsigned *state, float *N);
  bool wp_fill(dim3 g, dim3 b, cudaStream_t st, const float *x, const float *y, int W, int H, int T, const float *wx,
    const float *wy, const float *mean, void *X);
  bool wp_glob(dim3 g, dim3 b, cudaStream_t st, const float *vec, const float *h0, int replace, float *wp, float *glob);
  // the global-candidate vote (k_pc_votes, k_pc_vote_sums, k_pc_glob): v0[4], vo[3] as mvcuda_splat_mo.inl's PcVotes
  bool votes(cudaStream_t st, const float *bv, const float *h0, const int *v0, const int *vo, int nv, long long *key,
    long long *wq, long long *sum, float *glob);
}
