// Launcher bodies of the SplatFps Slang kernels of one variant (mvc_splat_kernels.slang), included inside the variant's
// namespace by mvcuda_splatf_slang.cpp (fast, SPLAT_SL_EXACT 0) and mvcuda_splatx_slang.cpp (exact, SPLAT_SL_EXACT 1)
// after the generated source; SPLK(name) names the variant's entry point. Arguments in the order of the entry points'
// parameters; an absent (null) optional buffer is replaced by another valid buffer of the call and flagged.

// the Slang struct LevelField (the field's buffer is a separate argument)
struct LevelFieldArg { int gw, gh, stride, sh; float still; };
struct PadArg { int GW, GH, px, py; };
static LevelFieldArg lfa(const mvc_slang::Field &f) { return { f.gw, f.gh, f.stride, f.sh, f.still }; }

void pad(dim3 g, dim3 b, cudaStream_t st, const float *src, int W, int H, float *dst, int GW, int GH, int px, int py)
{
  mvg::Args a;
  a.ro("src", src).val("W", W).val("H", H).rw("dst", dst).val("GW", GW).val("GH", GH).val("px", px).val("py", py);
  mvg::dispatch(SPLK(k_pad), g, b, st, a);
}

// tiles of 32 x 16 outputs (RD_TW x RD_TH in mvc_splat_kernels.slang), 256 threads; dst2 null: one pyramid; band
// (fast variant only) not null: also the band src - up(dst) (band2: src - up(dst2))
void reduce(int planes, cudaStream_t st, const float *src, int w, int h, float *dst, int ow, int oh, mvc_slang::RTaps D,
  float *dst2, mvc_slang::RTaps D2, float *band, float *band2)
{
  mvg::Args a;
  a.ro("src", src).val("w", w).val("h", h).rw("dst", dst).rw("dst2", dst2 ? dst2 : dst).val("ow", ow).val("oh", oh)
    .val("D", D).val("D2", D2).val("two", dst2 ? 1 : 0).rw("band", band ? band : dst)
    .rw("band2", band2 ? band2 : band ? band : dst).val("bands", band ? 1 : 0).val("planes", planes);
  mvg::dispatch(SPLK(k_reduce), dim3((ow + 31) / 32, (oh + 15) / 16, planes), dim3(256), st, a);
}

void band(dim3 g, dim3 b, cudaStream_t st, const float *low, int w, int h, const float *low1, int lw, int lh, float *band)
{
  mvg::Args a;
  a.ro("low", low).val("w", w).val("h", h).ro("low1", low1).val("lw", lw).val("lh", lh).rw("band", band);
  mvg::dispatch(SPLK(k_band), g, b, st, a);
}

void band2(dim3 g, dim3 b, cudaStream_t st, const float *low, int w, int h, const float *low1, const float *low1b,
  int lw, int lh, float *band, float *bandb)
{
  mvg::Args a;
  a.ro("low", low).val("w", w).val("h", h).ro("low1", low1).ro("low1b", low1b).val("lw", lw).val("lh", lh)
    .rw("band", band).rw("bandb", bandb);
  mvg::dispatch(SPLK(k_band2), g, b, st, a);
}

void splat_prep(dim3 g, dim3 b, cudaStream_t st, const float *F, int mw, int mh, float d, int n_side,
  mvc_slang::PrepArgs pa, float *G)
{
  mvg::Args a;
  a.ro("F", F).val("mw", mw).val("mh", mh).val("d", d).val("n_side", n_side).val("a", pa).rw("G", G);
  mvg::dispatch(SPLK(k_splat_prep), g, b, st, a);
}

void field_reduce2(dim3 g, dim3 b, cudaStream_t st, const float *F, int w, int h, float *o, int ow, int oh)
{
  mvg::Args a;
  a.ro("F", F).val("w", w).val("h", h).rw("o", o).val("ow", ow).val("oh", oh);
  mvg::dispatch(SPLK(k_field_reduce2), g, b, st, a);
}

#if SPLAT_SL_EXACT
// the vector assignment (k_assign_x; the fast variant uses k_assign of splat_hot.slang). bias32: 32 costs (the Slang
// struct Bias); rb null: forward side only
void assign(dim3 g, dim3 b, cudaStream_t st, const float *rf, const float *ef, const float *rb, const float *eb, int n,
  int w, int h, const float *bias32, float lam, float thresh, float ratio, float lenc, float *fwd, float *bwd)
{
  struct BiasArg { float b[32]; } bias;
  std::memcpy(bias.b, bias32, sizeof bias.b);
  mvg::Args a;
  a.ro("rf", rf).ro("ef", ef).ro("rb", rb ? rb : rf).ro("eb", eb).val("has_b", rb ? 1 : 0).val("n", n).val("w", w)
    .val("h", h).val("bias", bias).val("lam", lam).val("thresh", thresh).val("ratio", ratio).val("lenc", lenc)
    .rw("fwd", fwd).rw("bwd", bwd);
  mvg::dispatch(SPLK(k_assign), g, b, st, a);
}
#endif

void inplace(dim3 g, dim3 b, cudaStream_t st, const float *P, const float *N, int w, int h, mvc_slang::Field fp,
  mvc_slang::Field fn, float *acc)
{
  mvg::Args a;
  a.ro("P", P).ro("N", N).val("w", w).val("h", h).ro("Gp", fp.G).val("fp", lfa(fp)).ro("Gn", fn.G).val("fn", lfa(fn))
    .rw("acc", acc);
  mvg::dispatch(SPLK(k_inplace), g, b, st, a);
}

#if !SPLAT_SL_EXACT
void splat_s(dim3 g, dim3 b, cudaStream_t st, const float *P, const float *N, int w, int h, mvc_slang::Field fp,
  mvc_slang::Field fn, float *acc)
{
  mvg::Args a;
  a.ro("P", P).ro("N", N).val("w", w).val("h", h).ro("Gp", fp.G).val("fp", lfa(fp)).ro("Gn", fn.G).val("fn", lfa(fn))
    .rw("acc", acc);
  mvg::dispatch(SPLK(k_splat_s), g, b, st, a);
}
#else
// the counting sort of k_keys' output (k_sc_* in mvc_splat_kernels.slang): the order of cub's stable radix sort of
// (key, idx) for idx[i] = i. tmp: sort_cells_words(n, none + 1) words
static const size_t SC_BLOCK_N = 1024;
static size_t sc_levels(size_t n) // words of the scan totals of all levels of an n-element scan
{
  size_t w = 0;
  while (n > 1)
  {
    n = (n + SC_BLOCK_N - 1) / SC_BLOCK_N;
    w += n;
  }
  return w + 1;
}
size_t sort_cells_words(size_t n, size_t ncells)
{
  return 2 * (ncells + 1) + n + sc_levels(ncells + 1 > n ? ncells + 1 : n);
}
// exclusive scan of sc[off .. off + n) in place; level totals from sc[soff] on (sc_levels(n) words)
static void sc_scan(cudaStream_t st, unsigned *sc, int off, int n, int soff)
{
  const int nb = (int)((n + SC_BLOCK_N - 1) / SC_BLOCK_N);
  {
    mvg::Args x;
    x.rw("sc", sc).val("off", off).val("n", n).val("soff", soff);
    mvg::dispatch(SPLK(k_sc_scan), dim3((unsigned)nb), dim3(256), st, x);
  }
  if (nb > 1)
  {
    sc_scan(st, sc, soff, nb, soff + nb);
    mvg::Args x;
    x.rw("sc", sc).val("off", off).val("n", n).val("soff", soff);
    mvg::dispatch(SPLK(k_sc_add), dim3((unsigned)((n + 255) / 256)), dim3(256), st, x);
  }
}
void sort_cells(cudaStream_t st, const unsigned *key, int n, unsigned none, unsigned *tmp, unsigned *key_out,
  unsigned *idx_out)
{
  // tmp: counts / starts [nc + 1], slots used [nc + 1], flags of the pixels without a cell [n], scan totals
  const int nc = (int)none + 1;
  const int cnt = 0, used = nc + 1, nf = 2 * (nc + 1), sums = nf + n;
  cudaMemsetAsync(tmp, 0, sizeof(unsigned) * 2 * (nc + 1), st);
  const dim3 gn((unsigned)((n + 255) / 256));
  {
    mvg::Args x;
    x.ro("key", key).val("n", n).val("none", none).rw("sc", tmp).val("cnt", cnt).val("nf", nf);
    mvg::dispatch(SPLK(k_sc_count), gn, dim3(256), st, x);
  }
  // cell starts (the none group last: its count stays 0, its start is the number of placed pixels), flag ranks
  sc_scan(st, tmp, cnt, nc + 1, sums);
  sc_scan(st, tmp, nf, n, sums);
  {
    mvg::Args x;
    x.ro("key", key).val("n", n).val("none", none).rw("sc", tmp).val("start", cnt).val("nfs", nf).val("used", used)
      .rw("key_out", key_out).rw("idx_out", idx_out);
    mvg::dispatch(SPLK(k_sc_place), gn, dim3(256), st, x);
  }
  {
    mvg::Args x;
    x.val("none", none).ro("sc", tmp).val("start", cnt).rw("idx_out", idx_out);
    mvg::dispatch(SPLK(k_sc_order), dim3((unsigned)((none + 255) / 256)), dim3(256), st, x);
  }
}

void keys(dim3 g, dim3 b, cudaStream_t st, const float *pic, int w, int h, mvc_slang::Field f, int corner,
  unsigned none, unsigned *key, unsigned *idx)
{
  mvg::Args a;
  a.ro("pic", pic).val("w", w).val("h", h).ro("G", f.G).val("f", lfa(f)).val("corner", corner).val("none", none)
    .rw("key", key).rw("idx", idx);
  mvg::dispatch(SPLK(k_keys), g, b, st, a);
}

void ordered(dim3 g, dim3 b, cudaStream_t st, const float *pic, int w, int h, mvc_slang::Field f, int corner,
  unsigned none, const unsigned *key, const unsigned *idx, float *acc)
{
  mvg::Args a;
  a.ro("pic", pic).val("w", w).val("h", h).ro("G", f.G).val("f", lfa(f)).val("corner", corner).val("none", none)
    .ro("key", key).ro("idx", idx).rw("acc", acc);
  mvg::dispatch(SPLK(k_ordered), g, b, st, a);
}
#endif

void norm(dim3 g, dim3 b, cudaStream_t st, const float *acc, const float *accw, int vec, const float *P,
  const float *N, int w, int h, float d, const float *coarser, int cw, int ch, int clamp, float hole, float *out, int ow,
  int oh, int ox, int oy, const float *Pc, const float *Nc)
{
  // accw: the accumulator whose weight plane counts (plane layout only; interleaved cells carry their own)
  // Pc / Nc not null: P / N are low-pass pyramid levels and these the next coarser ones (cw x ch, as coarser)
  mvg::Args a;
  a.ro("acc", acc);
  if (!vec)
    a.ro("accw", accw);
  a.ro("P", P).ro("N", N).val("w", w).val("h", h).val("d", d)
    .ro("coarser", coarser ? coarser : acc).val("has_c", coarser ? 1 : 0).val("cw", cw).val("ch", ch)
    .val("clamp", clamp).val("hole", hole).rw("out", out).val("ow", ow).val("oh", oh).val("ox", ox).val("oy", oy)
    .ro("Pc", Pc ? Pc : P).ro("Nc", Pc ? Nc : N).val("lows", Pc ? 1 : 0);
#if SPLAT_SL_EXACT
  (void)vec;
  mvg::dispatch(SPLK(k_norm), g, b, st, a);
#else
  mvg::dispatch(vec ? SPLK(k_norm_v) : SPLK(k_norm), g, b, st, a);
#endif
}

#if !SPLAT_SL_EXACT
void norm_mix(dim3 g, dim3 b, cudaStream_t st, const float *acc, const float *P, const float *N, const float *coarser,
  const float *acc2, const float *P2, const float *N2, const float *coarser2, int vec, int w, int h, float d, int cw,
  int ch, float hole, float *out, int ow, int oh, int ox, int oy, const float *e, int mw, int mh, mvc_slang::BlendArgs ba,
  void *codes, mvc_slang::CodeFmt f, int code_planes, int cs, const float *Pc, const float *Nc, const float *Pc2,
  const float *Nc2)
{
  // Pc .. Nc2 not null: P .. N2 are low-pass pyramid levels and these the next coarser ones (cw x ch, as coarser)
  // without code planes the code buffers are never written (bound to out, which is there)
  unsigned char *cb = code_planes ? (unsigned char *)codes : (unsigned char *)out;
  float *fo = out ? out : (float *)cb;
  mvg::Args a;
  a.ro("acc", acc).ro("P", P).ro("N", N).ro("coarser", coarser).ro("acc2", acc2).ro("P2", P2).ro("N2", N2)
    .ro("coarser2", coarser2).val("w", w).val("h", h).val("d", d).val("cw", cw).val("ch", ch)
    .val("hole", hole).rw("out", fo).val("ow", ow).val("oh", oh).val("ox", ox).val("oy", oy).ro("e", e).val("mw", mw)
    .val("mh", mh).val("a", ba).rw("c8", (uint8_t *)cb).rw("c16", (uint16_t *)cb).val("f", f)
    .val("code_planes", code_planes);
  if (!vec)
    a.val("cs", cs); // the chroma column shift of the plane layout
  a.ro("Pc", Pc ? Pc : P).ro("Nc", Pc ? Nc : N).ro("Pc2", Pc ? Pc2 : P2).ro("Nc2", Pc ? Nc2 : N2)
    .val("lows", Pc ? 1 : 0);
  mvg::dispatch(vec ? SPLK(k_norm_mix_v) : SPLK(k_norm_mix), g, b, st, a);
}

void blend_unused(dim3 g, dim3 b, cudaStream_t st, const float *e, int mw, int mh, mvc_slang::BlendArgs ba,
  unsigned *unused)
{
  mvg::Args a;
  a.ro("e", e).val("mw", mw).val("mh", mh).val("a", ba).rw("unused", unused);
  mvg::dispatch(SPLK(k_blend_unused), g, b, st, a);
}
#endif

void blend_err(dim3 g, dim3 b, cudaStream_t st, const float *fP, const float *fN, int mw, int mh, float *e)
{
  mvg::Args a;
  a.ro("fP", fP).ro("fN", fN).val("mw", mw).val("mh", mh).rw("e", e);
  mvg::dispatch(SPLK(k_blend_err), g, b, st, a);
}

void blend_mix(dim3 g, dim3 b, cudaStream_t st, float *main, const float *second, int W, int H, const float *e, int mw,
  int mh, mvc_slang::BlendArgs ba)
{
  mvg::Args a;
  a.rw("main", main).ro("second", second).val("W", W).val("H", H).ro("e", e).val("mw", mw).val("mh", mh).val("a", ba);
  mvg::dispatch(SPLK(k_blend_mix), g, b, st, a);
}

// ME FIR taps: up to ME_PLAIN_TAPS as plain values (k_me_h / k_me_v), more from a device table (k_me_hb / k_me_vb)
constexpr int ME_PLAIN_TAPS = 56, ME_MAX_TAPS = 64;
struct MeTapsArg { float h[ME_PLAIN_TAPS]; };
static void me_args(mvg::Args &a, const float *taps, int tn, bool &plain, bool &ok)
{
  plain = tn <= ME_PLAIN_TAPS;
  ok = tn >= 1 && tn <= ME_MAX_TAPS;
  if (!ok)
    return;
  if (plain)
  {
    MeTapsArg t = {};
    std::memcpy(t.h, taps, sizeof(float) * tn);
    a.val("taps", t);
    return;
  }
  const float *d = (const float *)mvc_slang::dev_table(taps, sizeof(float) * tn);
  ok = d != nullptr;
  a.ro("taps", d);
}

bool me_h(dim3 g, dim3 b, cudaStream_t st, const float *y, int W, int H, const float *taps, int tn, float *out, int mw,
  int px, int sc)
{
  mvg::Args a;
  bool plain, ok;
  a.ro("y", y).val("W", W).val("H", H);
  me_args(a, taps, tn, plain, ok);
  if (!ok)
    return false;
  a.val("tn", tn).rw("out", out).val("mw", mw).val("px", px).val("sc", sc);
  mvg::dispatch(plain ? SPLK(k_me_h) : SPLK(k_me_hb), g, b, st, a);
  return true;
}

// k_me_h from the luma codes (8-bit: bytes, else 16-bit words), the taps always from the device table
bool me_h_codes(dim3 g, dim3 b, cudaStream_t st, const void *codes, int bits, int W, int H, const float *taps, int tn,
  float *out, int mw, int px, int sc)
{
  const float *d = tn >= 1 && tn <= ME_MAX_TAPS ? (const float *)mvc_slang::dev_table(taps, sizeof(float) * tn) : nullptr;
  if (!d)
    return false;
  mvg::Args a;
  if (bits != 8)
    a.ro("codes", (const uint16_t *)codes);
  else
    a.ro("codes", (const uint8_t *)codes);
  a.val("bits", bits).val("W", W).val("H", H).ro("taps", d).val("tn", tn).rw("out", out).val("mw", mw).val("px", px)
    .val("sc", sc);
  mvg::dispatch(bits != 8 ? SPLK(k_me_hc_u16) : SPLK(k_me_hc_u8), g, b, st, a);
  return true;
}

bool me_v(dim3 g, dim3 b, cudaStream_t st, const float *in, int mw, int H, const float *taps, int tn, float *out, int mh,
  int py, int sc)
{
  mvg::Args a;
  bool plain, ok;
  a.ro("in", in).val("mw", mw).val("H", H);
  me_args(a, taps, tn, plain, ok);
  if (!ok)
    return false;
  a.val("tn", tn).rw("out", out).val("mh", mh).val("py", py).val("sc", sc);
  mvg::dispatch(plain ? SPLK(k_me_v) : SPLK(k_me_vb), g, b, st, a);
  return true;
}

// rep: the table of first copies of the candidates (mvc_slang::cand_rep), or null
void absdfd(dim3 g, dim3 b, cudaStream_t st, const float *cur, const float *other, int w, int h, const float *vecs, int n,
  const int *rep, float *out)
{
  mvg::Args a;
  a.ro("cur", cur).ro("other", other).val("w", w).val("h", h).ro("vecs", vecs).val("n", n)
    .ro("crep", rep ? rep : (const int *)vecs).val("use_rep", rep ? 1 : 0).rw("out", out);
  mvg::dispatch(SPLK(k_absdfd), g, b, st, a);
}

#if SPLAT_SL_EXACT
void box_v(dim3 g, dim3 b, cudaStream_t st, const float *in, int w, int h, int size, int take_abs, float *out)
{
  mvg::Args a;
  a.ro("in", in).val("w", w).val("h", h).val("size", size).val("take_abs", take_abs).rw("out", out);
  mvg::dispatch(SPLK(k_box_v), g, b, st, a);
}

void box_h(dim3 g, dim3 b, cudaStream_t st, const float *in, int w, int h, int size, int average, float max_val,
  float *out)
{
  mvg::Args a;
  a.ro("in", in).val("w", w).val("h", h).val("size", size).val("average", average).val("max_val", max_val)
    .rw("out", out);
  mvg::dispatch(SPLK(k_box_h), g, b, st, a);
}
#else
void boxs_v(dim3 g, dim3 b, cudaStream_t st, const float *in, int w, int h, int size, int take_abs, const int *rep,
  float *out)
{
  mvg::Args a;
  a.ro("in", in).val("w", w).val("h", h).val("size", size).val("take_abs", take_abs)
    .ro("crep", rep ? rep : (const int *)in).val("use_rep", rep ? 1 : 0).rw("out", out);
  mvg::dispatch(SPLK(k_boxs_v), g, b, st, a);
}
#endif

void oppmin(dim3 g, dim3 b, cudaStream_t st, const float *e, int w, int h, int nplanes, float wq, int D, int mode,
  const int *rep, float *out)
{
  mvg::Args a;
  a.ro("e", e).val("w", w).val("h", h).val("nplanes", nplanes).val("wq", wq).val("D", D).val("mode", mode)
    .ro("crep", rep ? rep : (const int *)e).val("use_rep", rep ? 1 : 0).rw("out", out);
  mvg::dispatch(SPLK(k_oppmin), g, b, st, a);
}

void g3(dim3 g, dim3 b, cudaStream_t st, const float *in, int w, int h, int horizontal, float h0, float h1, float *out)
{
  mvg::Args a;
  a.ro("in", in).val("w", w).val("h", h).val("horizontal", horizontal).val("h0", h0).val("h1", h1).rw("out", out);
  mvg::dispatch(SPLK(k_g3), g, b, st, a);
}

void lf_d(dim3 g, dim3 b, cudaStream_t st, const float *v, const float *sm, int w, int h, mvc_slang::LfArgs la,
  const float *e0, const float *e1, float *out)
{
  mvg::Args a;
  a.ro("v", v).ro("sm", sm).val("w", w).val("h", h).val("a", la).ro("e0", e0 ? e0 : v).ro("e1", e1 ? e1 : v)
    .val("has_e", (e0 ? 1 : 0) | (e1 ? 2 : 0)).rw("out", out);
  mvg::dispatch(SPLK(k_lf_d), g, b, st, a);
}

void dfd(dim3 g, dim3 b, cudaStream_t st, const float *cur, const float *other, int w, int h, mvc_slang::Cands vecs,
  int n, float s, const int *rep, float *d, float *vout)
{
  mvg::Args a;
  a.ro("cur", cur).ro("other", other).val("w", w).val("h", h).ro("vecs", vecs.v)
    .ro("gtab", vecs.tab ? vecs.tab : (const int *)vecs.v).val("nbc", vecs.tab ? vecs.nbc : -1).val("n", n).val("s", s)
    .ro("crep", rep ? rep : (const int *)vecs.v).val("use_rep", rep ? 1 : 0).rw("d", d).rw("vout", vecs.tab ? vout : d);
  mvg::dispatch(SPLK(k_dfd), g, b, st, a);
}

void terms(dim3 g, dim3 b, cudaStream_t st, const float *cur, const float *vecs, const float *d, const float *err, int w,
  int h, int neg, float eps, float wscale, float *T)
{
  mvg::Args a;
  a.ro("cur", cur).ro("vecs", vecs).ro("d", d).ro("err", err).val("w", w).val("h", h).val("neg", neg).val("eps", eps)
    .val("wscale", wscale).rw("T", T);
  mvg::dispatch(SPLK(k_terms), g, b, st, a);
}

void solve(dim3 g, dim3 b, cudaStream_t st, const float *Bs, int w, int h, float *out)
{
  mvg::Args a;
  a.ro("Bs", Bs).val("w", w).val("h", h).rw("out", out);
  mvg::dispatch(SPLK(k_solve), g, b, st, a);
}

#if !SPLAT_SL_EXACT
// the fused refinement tile for box radius r (not 7: the strip kernel); false when no entry covers r or its block does
// not fit twice into an SM's shared memory (one block per SM leaves it latency-bound): the plane-wise path then runs
bool refine_fused(dim3 g, dim3 b, cudaStream_t st, const float *cur, const float *vecs, const float *d, const float *err,
  int w, int h, int neg, float eps, float wscale, int r, float *out)
{
  // one entry per radius (7: the strip kernel)
  static const mvg::Kernel ks[13] = { SPLK(k_refine_fused_r0), SPLK(k_refine_fused_r1), SPLK(k_refine_fused_r2),
    SPLK(k_refine_fused_r3), SPLK(k_refine_fused_r4), SPLK(k_refine_fused_r5), SPLK(k_refine_fused_r6),
    SPLK(k_refine_fused_r6), SPLK(k_refine_fused_r8), SPLK(k_refine_fused_r9), SPLK(k_refine_fused_r10),
    SPLK(k_refine_fused_r11), SPLK(k_refine_fused_r12) };
  if (r < 0 || r > 12 || r == 7)
    return false;
  const mvg::Kernel &k = ks[r];
  static int per_sm = -1, reserved = 0;
  if (per_sm < 0)
  {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&reserved, cudaDevAttrReservedSharedMemoryPerBlock, dev);
    cudaDeviceGetAttribute(&per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev);
    // latency-bound: prefer the largest shared-memory carve-out so more tiles fit per SM
    for (const mvg::Kernel &q : ks)
      cudaFuncSetAttribute(q.fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
  }
  const size_t need = sizeof(float) * 5 * (16 + 2 * r) * (32 + 2 * r);
  if (2 * (need + (size_t)reserved) > (size_t)per_sm)
    return false;
  mvg::Args a;
  a.ro("cur", cur).ro("vecs", vecs).ro("d", d).ro("err", err).val("w", w).val("h", h).val("neg", neg).val("eps", eps)
    .val("wscale", wscale).rw("outp", out);
  return mvg::dispatch(k, g, b, st, a) == cudaSuccess;
}
#endif

// MVC_F64SOFT=1: the integer double addition also on CUDA (the form other targets take; a test of its exactness).
// The kernel takes one thread per sum: 2 x (y1 - y0) threads in blocks of 64 (g of the caller counts one per row).
void tf_rows(dim3, dim3 b, cudaStream_t st, const float *fP, const float *fN, int W, int H, int x0, int x1, int y0,
  int y1, float cap, double *rows)
{
  static const bool soft = std::getenv("MVC_F64SOFT") && std::getenv("MVC_F64SOFT")[0] == '1';
  const dim3 g((2 * (y1 - y0) + 63) / 64);
  mvg::Args a;
  a.ro("fP", fP).ro("fN", fN).val("W", W).val("H", H).val("x0", x0).val("x1", x1).val("y0", y0).val("y1", y1)
    .val("cap", cap).rw("rows", (uint32_t *)rows);
  mvg::dispatch(soft ? SPLK(k_tf_rows_s) : SPLK(k_tf_rows), g, b, st, a);
}

void neg(dim3 g, dim3 b, cudaStream_t st, const float *in, size_t n, float *out)
{
  mvg::Args a;
  a.ro("in", in).val("n", (int)n).rw("out", out);
  mvg::dispatch(SPLK(k_neg), g, b, st, a);
}

void s0(dim3 g, dim3 b, cudaStream_t st, bool u16, const void *codes, mvc_slang::CodeFmt f, float *pad, int GW, int GH,
  int px, int py)
{
  mvg::Args a;
  if (u16)
    a.ro("codes", (const uint16_t *)codes);
  else
    a.ro("codes", (const uint8_t *)codes);
  a.val("f", f).rw("pad", pad).val("po", PadArg{ GW, GH, px, py });
  mvg::dispatch(u16 ? SPLK(k_s0_u16) : SPLK(k_s0_u8), g, b, st, a);
}

void pad_border(dim3 g, dim3 b, cudaStream_t st, float *pad, int GW, int GH, int px, int py, int W, int H)
{
  mvg::Args a;
  a.rw("pad", pad).val("po", PadArg{ GW, GH, px, py }).val("W", W).val("H", H);
  mvg::dispatch(SPLK(k_pad_border), g, b, st, a);
}

void s11(dim3 g, dim3 b, cudaStream_t st, bool u16, const float *in, mvc_slang::CodeFmt f, int c0, void *codes)
{
  mvg::Args a;
  a.ro("in", in).val("f", f).val("c0", c0);
  if (u16)
    a.rw("codes", (uint16_t *)codes);
  else
    a.rw("codes", (uint8_t *)codes);
  const bool centre = f.sub_w && f.centre;
  mvg::dispatch(u16 ? (centre ? SPLK(k_s11c_u16) : SPLK(k_s11_u16)) : (centre ? SPLK(k_s11c_u8) : SPLK(k_s11_u8)), g, b,
    st, a);
}
