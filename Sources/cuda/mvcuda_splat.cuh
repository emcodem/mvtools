// SplatFps picture build on the GPU: Laplacian-pyramid forward splatting, i.e. motion-compensated
// projection of both source pictures to the output time, band by band, with a normalised weighted sum, an in-place
// fallback blend and a cross-fade in holes. The host driver of the kernels (written in Slang, see below) and the
// host-memory entries. Included twice, by mvcuda_splat_exact.cu (SPLAT_EXACT) and
// mvcuda_splat_fast.cu, inside namespace SPLAT_NS; mvcuda_splat.cu exports the C entry and picks one.
//
// The algorithm and its exact CPU path: splatfps/core/splat_core.cpp. The exact path is the deterministic scalar
// path: float32 in a fixed evaluation order, no contraction, IEEE division and sqrt, exp through double; the fast CPU
// path and CUDA (exact=true) are checked bit for bit against it. Exact variant: every per-sample value is computed
// with the exact path's operations in the exact path's order, and the splats are added to each cell in the exact
// path's order (sorted passes, k_ordered), so it is bit-identical. Fast variant: FMA contraction, the single-precision
// exp and atomic splats (any order).
//
// Data: planes of float32, packed rows. A picture is 3 planes, a field 4 (vx, vy, err, local-fallback weight).
// Full-resolution fields are never stored: finest levels evaluate the x scale bilinear up-sampling of the
// ME-resolution projection field at the sample they need.
//
// Settings: splat::Config (splatfps/core/splat_config.h), from MvCudaSplatParams::config or the defaults of the
// picture size; the kernels get the values they use as arguments, the fixed filter tables come from splat_const.h.

#include "mvcuda_internal.h"
#include "mvcuda_splat_slang.h"
#include "../../splatfps/core/splat_config.h"

#include <cuda_runtime.h>

#include <cmath>
#include <vector>

#ifdef SPLAT_EXACT
#include <cub/device/device_radix_sort.cuh>
#endif

namespace SPLAT_NS
{
  constexpr int MAXL = splat::CFG_MAX_LEVELS + 1;
  // pyramid reduce taps (centre, distance 1, 2, 3), from splat::Config::pyr_reduce
  using RTaps = mvc_slang::RTaps;
  // the kernels of this variant are written in Slang (mvcuda_splat_slang.h: splat_exact.slang / splat_fast.slang, the
  // hot kernels of the fast variant in splat_hot.slang, the phase correlation in splat_pcorr.slang)
#ifdef SPLAT_EXACT
  namespace mvc_sl = ::mvc_slang_x;
#else
  namespace mvc_sl = ::mvc_slang_f;
#endif
  // a launcher that checks its arguments (bool) and refuses ones outside its entry points (the configuration checks
  // rule that out): the refusal is reported as a CUDA error of the calling thread (mvc_slang::refused), so the next
  // error check of the caller fails
#ifndef SPL_MUST
#define SPL_MUST(call) do { if (!(call)) ::mvc_slang::refused(#call); } while (0)
#endif

  // the settings of a parameter set: its Config, or the defaults of its picture size
  static splat::Config cfg_of(const MvCudaSplatParams &p)
  {
    return p.config ? *static_cast<const splat::Config *>(p.config) : splat::config_for_size(p.width, p.height);
  }

#ifndef SPLAT_EXACT
  // The fast variant's up-sampling (k_reduce's bands, k_norm: 32 x 16 outputs per 32 x 8 thread block) relies on a
  // separable expand kernel: taps (1/8, 3/4, 1/8) around an even output sample and (1/2, 1/2) at an odd one. The exact
  // variant keeps the full evaluation order.
  constexpr int UP_BW = 32, UP_BH = 16;
  constexpr float UP_E0 = 0.75f, UP_E1 = 0.125f, UP_O = 0.5f;
  static_assert(splat::PYR_EXPAND_A[0] == UP_E0 * UP_E0 && splat::PYR_EXPAND_A[1] == UP_E0 * UP_E1 &&
    splat::PYR_EXPAND_A[2] == UP_E1 * UP_E1, "expand kernel A not separable");
  static_assert(splat::PYR_EXPAND_B[0] == UP_E0 * UP_O && splat::PYR_EXPAND_B[1] == 0.0f &&
    splat::PYR_EXPAND_B[2] == UP_E1 * UP_O && splat::PYR_EXPAND_B[3] == 0.0f, "expand kernel B not separable");
  static_assert(splat::PYR_EXPAND_C[0] == UP_O * UP_O && splat::PYR_EXPAND_C[1] == 0.0f && splat::PYR_EXPAND_C[2] == 0.0f,
    "expand kernel C not separable");
#endif

  // ---- fields ----------------------------------------------------------------------------------------------------
  // projection field of one side at ME resolution (vectors scaled to the output time, weights, border): P (n_side 0)
  // moves by d of its forward vector, N by 1 - d of its backward vector; pr = 1 - that fraction is the side's temporal
  // proximity. Splat weight gain * pr, or gain * max(min_w, exp(-err / err_scale)) * pr with err_scale > 0; fallback
  // weight * pr. The border xb x yb ME pixels (the padding area) takes the nearest cell inside the picture. edge: the
  // fallback weight is dropped where the cell's own vector carries it out of the picture (splat::fallback_edge_keep_at,
  // margin edge_margin).
  using PrepArgs = mvc_slang::PrepArgs; // xb, yb, err_scale, min_w, gain, edge, edge_margin

  static PrepArgs prep_args(const splat::Config &c)
  {
    return { c.pad_x / c.scale, c.pad_y / c.scale, c.splat_err_scale, c.splat_min_weight, c.splat_gain, c.fallback_edge,
      c.fallback_edge_margin };
  }

  // the field of one level: the full-resolution field read with a stride, or the level's own coarse field
  struct LevelField
  {
    const float *G;  // ME-resolution projection field (stride > 0) or the coarse field (stride 0)
    int gw, gh;
    int stride;
    int sh;          // log2 of the ME scale (stride > 0)
    float still;     // vectors up to this long stay in place
  };

  static mvc_slang::Field slang_field(const LevelField &f) { return { f.G, f.gw, f.gh, f.stride, f.sh, f.still }; }

  // ---- one level ---------------------------------------------------------------------------------------------------
  // Accumulator layout. Vector accumulation (fast variant where the GPU code has float4 atomicAdd, compute capability
  // 9.0+: mvc_slang::vec_acc): a cell's four values (3 channels, weight) interleaved, one vector atomic per
  // contribution, and k_splat adds the in-place parts itself. Otherwise planes (the exact variant's ordered splats add
  // plane by plane; scalar atomics on interleaved cells measured several times slower) and k_inplace writes the
  // in-place parts first.

#ifdef SPLAT_EXACT
  // the stable sort of the ordered splats on the GPU with the exact Slang kernels' counting sort: always on Vulkan
  // (its cub stand-in sorts on the host), on CUDA with MVC_SPLAT_GPU_SORT=1 (a test of the same order); else cub
  static bool gpu_sort_cells()
  {
#ifdef MVG_VULKAN
    return true;
#else
    static const bool v = std::getenv("MVC_SPLAT_GPU_SORT") && std::getenv("MVC_SPLAT_GPU_SORT")[0] == '1';
    return v;
#endif
  }

  // Ordered splats (exact variant): the exact path adds the contributions side by side, corner by corner, source pixels
  // in raster order. One pass per side and corner: k_keys gives every source pixel its target cell (none = `none`), a
  // stable radix sort groups them by cell keeping the raster order, and k_ordered adds each cell's group in that order.
#endif

#ifdef SPLAT_EXACT
#define SPL_VEC 0
  constexpr int NORM_Z = 3;
#else
  constexpr int NORM_Z = 1;
#endif

  // the mix, in place on main (3 planes W x H): w = smoothstep of the bilinear error at the pixel, out = w main +
  // (1 - w) second
  using BlendArgs = mvc_slang::BlendArgs; // sc, off_x, off_y, elo, einv
  static BlendArgs blend_args(const splat::Config &c)
  {
    return { c.scale, c.pad_x, c.pad_y, (float)c.blend_err_lo, (float)(1.0 / (c.blend_err_hi - c.blend_err_lo)) };
  }

  // ---- host driver -------------------------------------------------------------------------------------------------
  struct Bufs
  {
    std::vector<std::pair<void *, size_t>> v;
    bool failed = false;
    float *get(size_t floats)
    {
      void *p = mvc::dev_alloc(floats * sizeof(float));
      if (!p)
        failed = true;
      else
        v.push_back({ p, floats * sizeof(float) });
      return (float *)p;
    }
    ~Bufs()
    {
      for (auto &b : v)
        mvc::dev_free(b.first, b.second);
    }
  };

  static dim3 grid(int w, int h, int z, dim3 b) { return dim3((w + b.x - 1) / b.x, (h + b.y - 1) / b.y, z); }
  // the samples one 32 x 8 block of k_band (exact) / k_norm covers (for grid())
  static dim3 up_cover()
  {
#ifdef SPLAT_EXACT
    return dim3(32, 8);
#else
    return dim3(UP_BW, UP_BH);
#endif
  }

  // Scratch of the picture build for one parameter set. A device context keeps one for its lifetime (no pool traffic and
  // no wait per frame); build_dev makes one per call.
  struct BuildScratch
  {
    Bufs B;
    splat::Config cfg;
    int W = 0, H = 0, L = 0, GW = 0, GH = 0, MW = 0, MH = 0;
    int lw[MAXL + 1], lh[MAXL + 1];
    float *proj[2], *low[2][MAXL + 1], *band[2][MAXL + 1], *acc, *rec[2];
    std::vector<float *> red[2]; // coarse fields made by repeated reduction, in the order build_run uses them
#ifdef SPLAT_EXACT
    unsigned *keys[2], *idxs[2];
    void *sort_tmp = nullptr;
    size_t sort_bytes = 0;
#else
    unsigned *unused; // per ME cell: the builds of the two-build blend the mix does not take (k_blend_unused)
#endif
    // -4 bad parameters, -2 out of device memory
    int alloc(const splat::Config &c, int width, int height, cudaStream_t st)
    {
      cfg = c;
      W = width;
      H = height;
      L = c.levels;
      if (W < 16 || H < 16 || L < 0 || L >= MAXL || c.stride_max < 1)
        return -4;
      GW = W + 2 * c.pad_x;
      GH = H + 2 * c.pad_y;
      MW = GW / c.scale;
      MH = GH / c.scale;
      lw[0] = GW;
      lh[0] = GH;
      for (int i = 0; i < L; i++)
      {
        lw[i + 1] = (lw[i] + 1) / 2;
        lh[i + 1] = (lh[i] + 1) / 2;
      }
      for (int s = 0; s < 2; s++)
      {
        proj[s] = B.get((size_t)4 * MW * MH);
        for (int i = 0; i <= L; i++)
        {
          low[s][i] = B.get((size_t)3 * lw[i] * lh[i]);
          band[s][i] = i < L ? B.get((size_t)3 * lw[i] * lh[i]) : low[s][i];
        }
      }
      acc = B.get((size_t)4 * (GW + 1) * (GH + 1));
      // reconstruction of the levels above 0 (level 0 goes straight to the output): rec[i & 1], largest i = 2 / 1
      rec[0] = B.get((size_t)3 * (L >= 2 ? lw[2] * lh[2] : 1));
      rec[1] = B.get((size_t)3 * (L >= 1 ? lw[1] * lh[1] : 1));
      // the reductions build_run makes (same walk over the levels)
      const int log2max = splat::ilog2(c.scale);
      bool have = false;
      int cw = MW, chh = MH;
      for (int i = 0; i <= L; i++)
      {
        if ((1 << i) <= c.stride_max)
          continue;
        const int nred = have ? 1 : i - log2max;
        for (int r = 0; r < nred; r++)
        {
          cw /= 2;
          chh /= 2;
          for (int s = 0; s < 2; s++)
            red[s].push_back(B.get((size_t)4 * cw * chh));
        }
        have = true;
      }
#ifdef SPLAT_EXACT
      const size_t npix = (size_t)GW * GH;
      for (int k = 0; k < 2; k++)
      {
        keys[k] = (unsigned *)B.get(npix);
        idxs[k] = (unsigned *)B.get(npix);
      }
      cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, keys[0], keys[1], idxs[0], idxs[1], (int)npix, 0, 32, st);
      // or the counting sort of the exact Slang kernels (gpu_sort_cells)
      sort_bytes = std::max(sort_bytes, 4 * mvc_sl::sort_cells_words(npix, (size_t)(GW + 1) * (GH + 1) + 1));
      sort_tmp = B.get((sort_bytes + 3) / 4);
#else
      unused = (unsigned *)B.get((size_t)MW * MH);
#endif
      return B.failed ? -2 : 0;
    }
    // a picture's own pyramid (bands 0 .. L - 1 and the coarsest low-pass level L) in one buffer of pyr_floats();
    // each level starts on a 256-byte boundary (an odd 3 x width x height of a level, e.g. at 719x433, would leave the next level
    // misaligned for vector loads and for storage-buffer offsets, which devices may require up to 256 bytes)
    static size_t pyr_level_floats(int w, int h)
    {
      return ((size_t)3 * w * h + 63) & ~(size_t)63;
    }
    // first 1: without level 0 (band[0] is left as it is)
    size_t pyr_floats(int first = 0) const
    {
      size_t n = 0;
      for (int i = first; i <= L; i++)
        n += pyr_level_floats(lw[i], lh[i]);
      return n;
    }
    void pyr_ptrs(float *base, float **band, int first = 0) const
    {
      for (int i = first; i <= L; i++)
      {
        band[i] = base;
        base += pyr_level_floats(lw[i], lh[i]);
      }
    }
  };

  // L2 cache size of the current device in bytes (queried once)
  static size_t l2_bytes()
  {
    static size_t v = 0;
    if (!v)
    {
      int dev = 0, b = 0;
      cudaGetDevice(&dev);
      cudaDeviceGetAttribute(&b, cudaDevAttrL2CacheSize, dev);
      v = b > 0 ? (size_t)b : (size_t)1 << 20;
    }
    return v;
  }

  // pad P (3 planes W x H) and decompose it into a Laplacian pyramid: low[0 .. L] the low-pass levels (low[L] is
  // band[L], the coarsest level), band[0 .. L - 1] the bands. padded: low[0] already holds P padded with S's border
  // (another pyramid of the same picture made it), so P is not read. low1: low[1] is already there (k_reduce with two
  // tap sets, made together with another pyramid of the picture).
  // band0 false: the level-0 band is left out (made together with another pyramid's: k_reduce with two tap sets in
  // the fast variant, k_band2 in the exact one). band null (fast variant): no bands, the low-pass levels only.
  static void pyramid_run(cudaStream_t st, const BuildScratch &S, const float *P, float *const *low, float *const *band,
    bool padded = false, bool low1 = false, bool band0 = true)
  {
    const splat::Config &cfg = S.cfg;
    const int L = S.L;
    const int *lw = S.lw, *lh = S.lh;
    const RTaps rt = { cfg.pyr_reduce[0], cfg.pyr_reduce[1], cfg.pyr_reduce[2], cfg.pyr_reduce[3] };
    const dim3 blk(32, 8);
    if (!padded)
      mvc_sl::pad(grid(S.GW, S.GH, 3, blk), blk, st, P, S.W, S.H, low[0], S.GW, S.GH, cfg.pad_x, cfg.pad_y);
#ifndef SPLAT_EXACT
    // the fast variant makes each band in the reduce of its level (low1 always comes with band0 false there)
    for (int i = low1 ? 1 : 0; i < L; i++)
      mvc_sl::reduce(3, st, low[i], lw[i], lh[i], low[i + 1], lw[i + 1], lh[i + 1], rt, nullptr, rt, band ? band[i] : nullptr);
#else
    const dim3 blk_up = up_cover();
    for (int i = low1 ? 1 : 0; i < L; i++)
      mvc_sl::reduce(3, st, low[i], lw[i], lh[i], low[i + 1], lw[i + 1], lh[i + 1], rt, nullptr, rt);
    for (int i = band0 ? 0 : 1; i < L; i++)
      mvc_sl::band(grid(lw[i], lh[i], 3, blk_up), blk, st, low[i], lw[i], lh[i], low[i + 1], lw[i + 1], lh[i + 1], band[i]);
#endif
  }

#ifndef SPLAT_EXACT
  static bool splat_vec_acc() { return mvc_slang::vec_acc(); }

  // accumulator layout of k_norm / k_norm_mix: 1 interleaved cells (vector accumulation), 0 planes
#ifdef MVG_VULKAN
#define SPL_VEC 0 // k_splat writes the plane layout on targets without 4-float atomics (acc_add in splat_hot.slang)
#else
#define SPL_VEC (splat_vec_acc() ? 1 : 0)
#endif

  // true when a second build splatted with the same fields needs no weight plane of its own (3-plane accumulator,
  // the first build's weight plane counts for both): k_splat writing planes
  static bool splat_shared_weight() { return splat_vec_acc() && !SPL_VEC; }

  // k_splat (vector accumulation, splat_hot.slang) or k_splat_s (planes). splat_shared_weight() only: wgt false:
  // without the weight plane; cs 1: chroma planes of the even columns only; sk.bit != 0: without the colour of the
  // pixels whose build the mix does not take (map unused). k_splat only: Pc / Nc not null: P / N are low-pass
  // pyramid levels and Pc / Nc (cw x ch) the next coarser ones; the splat forms the band
  static void run_splat(dim3 g, dim3 b, cudaStream_t st, const float *P, const float *N, int w, int h,
    const LevelField &fp, const LevelField &fn, float *acc, bool wgt = true, int cs = 0,
    const unsigned *unused = nullptr, mvc_slang::ColSkip sk = {}, const float *Pc = nullptr,
    const float *Nc = nullptr, int cw = 0, int ch = 0)
  {
    if (splat_vec_acc())
      mvc_slang::splat(g, b, st, P, N, w, h, slang_field(fp), slang_field(fn), acc, wgt, cs, unused, sk, Pc, Nc, cw,
        ch);
    else
      mvc_sl::splat_s(g, b, st, P, N, w, h, slang_field(fp), slang_field(fn), acc);
  }
#endif

  // The picture build on device buffers: P, N 3 planes W x H, fwdP / bwdN 4 planes of the ME grid, dout 3 planes W x H.
  // Steps: pad and decompose both pictures into Laplacian pyramids, projection fields of both sides, per-level fields,
  // then per level from coarse to fine: in-place weights, splats, normalisation plus reconstruction; finally crop.
  // Only queues work on st (S belongs to st until it is done). -2 on a launch failure.
  // pyrP / pyrN: the pictures' pyramids made by pyramid_run (BuildScratch::pyr_ptrs layout), or null: made here.
  //
  // the per-level fields of both sides into lf: projection fields at ME resolution (k_splat_prep), then per level a
  // stride into them, or own coarse fields made by repeated reduction (the first coarse level from the ME-resolution
  // field, 1 / scale)
  static void level_fields(cudaStream_t st, BuildScratch &S, const float *fwdP, const float *bwdN, float d,
    LevelField (&lf)[2][MAXL + 1])
  {
    const splat::Config &cfg = S.cfg;
    const int L = S.L, MW = S.MW, MH = S.MH, sh = splat::ilog2(cfg.scale);
    const PrepArgs pa = prep_args(cfg);
    const dim3 blk(32, 8);
    const float *me[2] = { fwdP, bwdN };
    for (int s = 0; s < 2; s++)
      mvc_sl::splat_prep(grid(MW, MH, 1, blk), blk, st, me[s], MW, MH, d, s, pa, S.proj[s]);
    const int log2max = sh;
    const float *cur[2] = { nullptr, nullptr };
    size_t ri = 0;
    int cw = MW, chh = MH;
    for (int i = 0; i <= L; i++)
    {
      const int stv = 1 << i;
      if (stv <= cfg.stride_max)
      {
        for (int s = 0; s < 2; s++)
          lf[s][i] = { S.proj[s], MW, MH, stv, sh, cfg.still_vector };
        continue;
      }
      const int nred = cur[0] ? 1 : i - log2max;
      for (int r = 0; r < nred; r++, ri++)
      {
        const int ow = cw / 2, oh = chh / 2;
        for (int s = 0; s < 2; s++)
        {
          const float *from = cur[s] ? cur[s] : S.proj[s];
          float *o = S.red[s][ri];
          mvc_sl::field_reduce2(grid(ow, oh, 4, blk), blk, st, from, cw, chh, o, ow, oh);
          cur[s] = o;
        }
        cw = ow;
        chh = oh;
      }
      for (int s = 0; s < 2; s++)
        lf[s][i] = { cur[s], cw, chh, 0, sh, cfg.still_vector };
    }
  }

  static int build_run(cudaStream_t st, BuildScratch &S, const float *P, const float *N, const float *fwdP,
    const float *bwdN, float d, float *dout, float *const *pyrP = nullptr, float *const *pyrN = nullptr)
  {
    const splat::Config &cfg = S.cfg;
    const int W = S.W, H = S.H, L = S.L;
    const int *lw = S.lw, *lh = S.lh;
    const dim3 blk(32, 8), blk_up = up_cover();
    const float *src[2] = { P, N };
    float *const *pyr[2] = { pyrP, pyrN };
    const float *band[2][MAXL + 1];
    for (int s = 0; s < 2; s++)
    {
      if (!pyr[s])
        pyramid_run(st, S, src[s], S.low[s], S.band[s]);
      for (int i = 0; i <= L; i++)
        band[s][i] = pyr[s] ? pyr[s][i] : S.band[s][i];
    }
    LevelField lf[2][MAXL + 1];
    level_fields(st, S, fwdP, bwdN, d, lf);
    // levels from coarse to fine, each reconstructed on the way
    const float *prev = nullptr;
    int pw = 0, ph = 0;
    for (int i = L; i >= 0; i--)
    {
      const int w = lw[i], h = lh[i];
#ifdef SPLAT_EXACT
      cudaMemsetAsync(S.acc, 0, sizeof(float) * 4 * (w + 1) * (h + 1), st);
      mvc_sl::inplace(grid(w, h, 1, blk), blk, st, band[0][i], band[1][i], w, h, slang_field(lf[0][i]), slang_field(lf[1][i]), S.acc);
      {
        const size_t n = (size_t)w * h;
        const unsigned none = (unsigned)((size_t)(w + 1) * (h + 1));
        int bits = 1;
        while ((1ull << bits) <= none)
          bits++;
        for (int side = 0; side < 2; side++)
          for (int corner = 0; corner < 4; corner++)
          {
            mvc_sl::keys(grid(w, h, 1, blk), blk, st, band[side][i], w, h, slang_field(lf[side][i]), corner, none, S.keys[0], S.idxs[0]);
            size_t tb = S.sort_bytes;
            if (gpu_sort_cells())
              mvc_sl::sort_cells(st, S.keys[0], (int)n, none, (unsigned *)S.sort_tmp, S.keys[1], S.idxs[1]);
            else if (cub::DeviceRadixSort::SortPairs(S.sort_tmp, tb, S.keys[0], S.keys[1], S.idxs[0], S.idxs[1], (int)n,
                       0, bits, st) != cudaSuccess)
              return -2;
            mvc_sl::ordered((unsigned)((n + 255) / 256), 256, st, band[side][i], w, h, slang_field(lf[side][i]), corner, none, S.keys[1], S.idxs[1], S.acc);
          }
      }
#else
      // with vector accumulation k_splat adds the in-place parts too (side by side, into a zeroed accumulator)
      cudaMemsetAsync(S.acc, 0, sizeof(float) * 4 * (w + 1) * (h + 1), st);
      if (!splat_vec_acc())
        mvc_sl::inplace(grid(w, h, 1, blk), blk, st, band[0][i], band[1][i], w, h, slang_field(lf[0][i]), slang_field(lf[1][i]), S.acc);
      run_splat(grid(w, h, 2, blk), blk, st, band[0][i], band[1][i], w, h, lf[0][i], lf[1][i], S.acc);
#endif
      // the finest level goes straight into dout without the border (W x H at pad_x, pad_y)
      if (i == 0)
        mvc_sl::norm(grid(w, h, NORM_Z, blk_up), blk, st, S.acc, S.acc, SPL_VEC, band[0][i], band[1][i], w, h, d, prev, pw, ph, 1, cfg.hole_weight, dout, W, H, cfg.pad_x, cfg.pad_y);
      else
      {
        float *o = S.rec[i & 1];
        mvc_sl::norm(grid(w, h, NORM_Z, blk_up), blk, st, S.acc, S.acc, SPL_VEC, band[0][i], band[1][i], w, h, d, prev, pw, ph, 0, cfg.hole_weight, o, w, h, 0, 0);
        prev = o;
        pw = w;
        ph = h;
      }
    }
    return cudaPeekAtLastError() == cudaSuccess ? 0 : -2;
  }

  // the two-build blend after both builds: error map of the ME fields into e (MW x MH), then the mix into main
  // (3 planes W x H, in place) with second
  static void blend_run(cudaStream_t st, const splat::Config &cfg, const float *fwdP, const float *bwdN, int MW, int MH,
    float *e, float *main, const float *second, int W, int H)
  {
    const dim3 blk(32, 8);
    mvc_sl::blend_err(grid(MW, MH, 1, blk), blk, st, fwdP, bwdN, MW, MH, e);
    mvc_sl::blend_mix(grid(W, H, 1, blk), blk, st, main, second, W, H, e, MW, MH, blend_args(cfg));
  }

#ifndef SPLAT_EXACT
  // true when the two builds can share their fields and finest pass (build_run_blend): vector accumulation (k_splat
  // adds the in-place parts), the same level count and sizes (the second build differs only in its pyramid filter)
  // and at least one level above the finest
  static bool blend_fusable(const BuildScratch &S, const BuildScratch &S2)
  {
    if (!splat_vec_acc() || S.L != S2.L || S.L < 1 || S.GW != S2.GW || S.GH != S2.GH || S.MW != S2.MW || S.MH != S2.MH)
      return false;
    return S.cfg.scale == S2.cfg.scale && S.cfg.stride_max == S2.cfg.stride_max;
  }

  // Both builds of the two-build blend and the mix (fast variant): the fields once (S's scratch), per level a splat
  // pass per build, the coarser levels normalised per build, the finest level of both normalised and mixed straight
  // into dout. pyr / pyr2: the pictures' pyramids of the two builds (null: made here,
  // the second from the first one's padded picture). e: the error map (S.MW x S.MH). code_planes > 0: planes
  // 0 .. code_planes - 1 go straight into the output code planes codes (format cf, as k_s11 writes them), only the
  // others into dout, which is then read only the way the format takes its samples (chroma of 2:1 left-sited
  // columns: the even columns).
  static int build_run_blend(cudaStream_t st, BuildScratch &S, BuildScratch &S2, const float *P, const float *N,
    const float *fwdP, const float *bwdN, float d, float *dout, float *e, float *const *pyrP, float *const *pyrN,
    float *const *pyr2P, float *const *pyr2N, void *codes = nullptr, mvc_slang::CodeFmt cf = {}, int code_planes = 0,
    bool lows = false)
  {
    const splat::Config &cfg = S.cfg;
    const int W = S.W, H = S.H, L = S.L;
    const int *lw = S.lw, *lh = S.lh;
    const dim3 blk(32, 8), blk_up = up_cover();
    const float *src[2] = { P, N };
    float *const *pyr[2][2] = { { pyrP, pyrN }, { pyr2P, pyr2N } };
    const float *band[2][2][MAXL + 1]; // [build][side][level]
    for (int s = 0; s < 2; s++)
    {
      if (!pyr[0][s])
        pyramid_run(st, S, src[s], S.low[s], S.band[s]);
      if (!pyr[1][s])
      {
        // the second pyramid from the first one's padded picture (same border)
        float *low[MAXL + 1];
        for (int i = 0; i <= L; i++)
          low[i] = S2.low[s][i];
        low[0] = pyr[0][s] ? nullptr : S.low[s][0];
        pyramid_run(st, S2, src[s], low[0] ? low : S2.low[s], S2.band[s], low[0] != nullptr);
      }
      for (int i = 0; i <= L; i++)
      {
        band[0][s][i] = pyr[0][s] ? pyr[0][s][i] : S.band[s][i];
        band[1][s][i] = pyr[1][s] ? pyr[1][s][i] : S2.band[s][i];
      }
    }
    LevelField lf[2][MAXL + 1];
    level_fields(st, S, fwdP, bwdN, d, lf);
    mvc_sl::blend_err(grid(S.MW, S.MH, 1, blk), blk, st, fwdP, bwdN, S.MW, S.MH, e);
    const BlendArgs ba = blend_args(cfg);
    const bool cs0 = splat_shared_weight() && code_planes > 0 && cf.sub_w == 1 && !cf.centre && cfg.pad_x % 2 == 0;
    // The finest splats leave out the colour of a build where the mix weight of that build is exactly 0 (the weight
    // plane stays complete): with planes, a power-of-two scale and the error map read at the accumulator's own
    // coordinates (k_norm_mix below: output origin = padding = the map's offset)
    const bool skip = splat_shared_weight() && (cfg.scale & (cfg.scale - 1)) == 0;
    if (skip)
      mvc_sl::blend_unused(grid(S.MW, S.MH, 1, blk), blk, st, e, S.MW, S.MH, ba, S.unused);
    const float *prev[2] = { nullptr, nullptr };
    int pw = 0, ph = 0;
    for (int i = L; i >= 0; i--)
    {
      const int w = lw[i], h = lh[i];
      // The finest level with planes, where the output takes its chroma from the even columns only (code planes
      // with left-sited 2:1 columns; the padding is even, so the parity is that of the padded grid): the chroma
      // planes hold those columns only, and k_norm_mix writes no chroma sample of an odd column
      const int cs = i == 0 && cs0 ? 1 : 0;
      const size_t pbytes = sizeof(float) * (w + 1) * (h + 1), cbytes = sizeof(float) * ((w + 1 + cs) >> cs) * (h + 1);
      // one splat pass per build, each right after its accumulator is cleared (the memset leaves it in L2, where the
      // atomics then hit; clearing it in the previous normalisation instead measured 14 % slower at HD); a single
      // pass into both accumulators measured slower too (twice the atomic working set in L2 at once).
      // The weights depend on the fields only, so with planes the second build goes without a weight plane: both
      // normalisations read the first build's (the same addends; only the order of the atomics differs)
      const bool w1 = splat_shared_weight();
      const float *accw2 = w1 ? S.acc : S2.acc;
      cudaMemsetAsync(S.acc, 0, 2 * (pbytes + cbytes), st);
      const mvc_slang::ColSkip sk = { i == 0 && skip ? 1 : 0, splat::ilog2(cfg.scale), S.MW, S.MH };
      // lows: the pyramids hold low-pass levels; below the coarsest one the splats and the cross-fade at holes form
      // the band with the next level
      const bool lw_i = lows && i < L;
      const float *c[2][2] = { { nullptr, nullptr }, { nullptr, nullptr } }; // [build][side]
      if (lw_i)
        for (int k = 0; k < 4; k++)
          c[k >> 1][k & 1] = band[k >> 1][k & 1][i + 1];
      const int cw = lw_i ? lw[i + 1] : 0, ch = lw_i ? lh[i + 1] : 0;
      run_splat(grid(w, h, 2, blk), blk, st, band[0][0][i], band[0][1][i], w, h, lf[0][i], lf[1][i], S.acc, true, cs, S.unused, sk, c[0][0], c[0][1], cw, ch);
      cudaMemsetAsync(S2.acc, 0, (w1 ? 1 : 2) * pbytes + 2 * cbytes, st);
      run_splat(grid(w, h, 2, blk), blk, st, band[1][0][i], band[1][1][i], w, h, lf[0][i], lf[1][i], S2.acc, !w1, cs, S.unused, { 2 * sk.bit, sk.sh, sk.mw, sk.mh }, c[1][0], c[1][1], cw, ch);
      if (i == 0)
        mvc_sl::norm_mix(grid(w, h, 1, blk_up), blk, st, S.acc, band[0][0][i], band[0][1][i], prev[0], S2.acc, band[1][0][i], band[1][1][i], prev[1], SPL_VEC, w, h, d, pw, ph, cfg.hole_weight, dout, W, H, cfg.pad_x, cfg.pad_y, e, S.MW, S.MH, ba, codes, cf, code_planes, cs, c[0][0], c[0][1], c[1][0], c[1][1]);
      else
      {
        float *o = S.rec[i & 1], *o2 = S2.rec[i & 1];
        mvc_sl::norm(grid(w, h, NORM_Z, blk_up), blk, st, S.acc, S.acc, SPL_VEC, band[0][0][i], band[0][1][i], w, h, d, prev[0], pw, ph, 0, cfg.hole_weight, o, w, h, 0, 0, c[0][0], c[0][1]);
        mvc_sl::norm(grid(w, h, NORM_Z, blk_up), blk, st, S2.acc, accw2, SPL_VEC, band[1][0][i], band[1][1][i], w, h, d, prev[1], pw, ph, 0, S2.cfg.hole_weight, o2, w, h, 0, 0, c[1][0], c[1][1]);
        prev[0] = o;
        prev[1] = o2;
        pw = w;
        ph = h;
      }
    }
    return cudaPeekAtLastError() == cudaSuccess ? 0 : -2;
  }
#endif

  // build_run with its own scratch; waits for st before returning (the scratch goes back to the pool). part -1: the
  // whole build (with the two-build blend when the settings have it); 0: the main build alone; 1: the second build
  // alone (splat::blend_config).
  static int build_dev(const MvCudaSplatParams &p, cudaStream_t st, const float *P, const float *N, const float *fwdP,
    const float *bwdN, float d, float *dout, int part = -1)
  {
    const splat::Config cfg = cfg_of(p);
    const bool blend = part < 0 && cfg.blend_sigma > 0.0;
    int rc;
    {
      BuildScratch S, S2;
      Bufs B;
      rc = S.alloc(part == 1 ? splat::blend_config(cfg) : cfg, p.width, p.height, st);
#ifndef SPLAT_EXACT
      if (!rc && blend)
      {
        float *e = B.get((size_t)S.MW * S.MH);
        rc = B.failed ? -2 : S2.alloc(splat::blend_config(cfg), p.width, p.height, st);
        if (!rc && blend_fusable(S, S2))
        {
          rc = build_run_blend(st, S, S2, P, N, fwdP, bwdN, d, dout, e, nullptr, nullptr, nullptr, nullptr);
          if (cudaStreamSynchronize(st) != cudaSuccess || cudaGetLastError() != cudaSuccess)
            return -2;
          return rc;
        }
      }
#endif
      if (!rc)
        rc = build_run(st, S, P, N, fwdP, bwdN, d, dout);
      if (!rc && blend)
      {
        float *second = B.get((size_t)3 * p.width * p.height), *e = B.get((size_t)S.MW * S.MH);
        rc = B.failed ? -2 : S2.alloc(splat::blend_config(cfg), p.width, p.height, st);
        if (!rc)
          rc = build_run(st, S2, P, N, fwdP, bwdN, d, second);
        if (!rc)
          blend_run(st, cfg, fwdP, bwdN, S.MW, S.MH, e, dout, second, p.width, p.height);
      }
      if (cudaStreamSynchronize(st) != cudaSuccess || cudaGetLastError() != cudaSuccess)
        return -2;
    }
    return rc;
  }

  int build_host(const MvCudaSplatParams &p, const float *P, const float *N, const float *fwdP, const float *bwdN, float d,
    float *out, int part)
  {
    const splat::Config cfg = cfg_of(p);
    const int W = p.width, H = p.height, MW = splat::me_width(cfg, W), MH = splat::me_height(cfg, H);
    mvc::StreamLease lease;
    cudaStream_t st = lease.s;
    Bufs B;
    float *src[2] = { B.get((size_t)3 * W * H), B.get((size_t)3 * W * H) };
    float *me[2] = { B.get((size_t)4 * MW * MH), B.get((size_t)4 * MW * MH) };
    float *dout = B.get((size_t)3 * W * H);
    if (B.failed)
      return -2;
    const float *host_src[2] = { P, N }, *host_me[2] = { fwdP, bwdN };
    for (int s = 0; s < 2; s++)
    {
      cudaMemcpyAsync(src[s], host_src[s], sizeof(float) * 3 * W * H, cudaMemcpyHostToDevice, st);
      cudaMemcpyAsync(me[s], host_me[s], sizeof(float) * 4 * MW * MH, cudaMemcpyHostToDevice, st);
    }
    int rc = build_dev(p, st, src[0], src[1], me[0], me[1], d, dout, part);
    if (rc)
      return rc;
    cudaMemcpyAsync(out, dout, sizeof(float) * 3 * W * H, cudaMemcpyDeviceToHost, st);
    if (cudaStreamSynchronize(st) != cudaSuccess || cudaGetLastError() != cudaSuccess)
      return -2;
    return 0;
  }

  // ---- host-memory entries of single build stages (tests)
  // one data set: host -> device for every input, the kernels, device -> host for the output
  struct HostRun
  {
    mvc::StreamLease lease;
    Bufs B;
    ~HostRun() { cudaStreamSynchronize(lease.s); } // before the buffers go back (an early return may leave copies queued)
    float *up(const float *h, size_t n)
    {
      float *d = B.get(n);
      if (d)
        cudaMemcpyAsync(d, h, sizeof(float) * n, cudaMemcpyHostToDevice, lease.s);
      return d;
    }
    int down(float *h, const float *d, size_t n)
    {
      cudaMemcpyAsync(h, d, sizeof(float) * n, cudaMemcpyDeviceToHost, lease.s);
      return (cudaStreamSynchronize(lease.s) != cudaSuccess || cudaGetLastError() != cudaSuccess) ? -2 : 0;
    }
  };

  // one pyramid reduce step of one plane (w x h) with the main taps or (second) those of the second build
  int pyr_reduce_host(const MvCudaSplatParams &p, const float *src, int w, int h, int second, float *dst)
  {
    const splat::Config cfg = cfg_of(p);
    const float *t = second ? cfg.blend_reduce : cfg.pyr_reduce;
    const RTaps rt = { t[0], t[1], t[2], t[3] };
    const int oh = (h + 1) / 2, ow = (w + 1) / 2;
    HostRun R;
    float *s = R.up(src, (size_t)w * h), *o = R.B.get((size_t)ow * oh);
    if (R.B.failed)
      return -2;
    mvc_sl::reduce(1, R.lease.s, s, w, h, o, ow, oh, rt, nullptr, rt);
    return R.down(dst, o, (size_t)ow * oh);
  }

  // the projection field of one side (k_splat_prep) on a w x h field
  int border_weight_host(const MvCudaSplatParams &p, const float *F, int w, int h, float d, int n_side, float *G)
  {
    const splat::Config cfg = cfg_of(p);
    HostRun R;
    const size_t n = (size_t)4 * w * h;
    float *f = R.up(F, n), *g = R.B.get(n);
    if (R.B.failed)
      return -2;
    const dim3 blk(32, 8);
    mvc_sl::splat_prep(grid(w, h, 1, blk), blk, R.lease.s, f, w, h, d, n_side, prep_args(cfg), g);
    return R.down(G, g, n);
  }

  int blend_error_map_host(const MvCudaSplatParams &p, const float *fwdP, const float *bwdN, float *e)
  {
    const splat::Config cfg = cfg_of(p);
    const int MW = splat::me_width(cfg, p.width), MH = splat::me_height(cfg, p.height);
    HostRun R;
    const size_t n = (size_t)MW * MH;
    float *a = R.up(fwdP, 4 * n), *b = R.up(bwdN, 4 * n), *o = R.B.get(n);
    if (R.B.failed)
      return -2;
    const dim3 blk(32, 8);
    mvc_sl::blend_err(grid(MW, MH, 1, blk), blk, R.lease.s, a, b, MW, MH, o);
    return R.down(e, o, n);
  }

  int blend_mix_host(const MvCudaSplatParams &p, const float *main, const float *second, const float *e, float *out)
  {
    const splat::Config cfg = cfg_of(p);
    const int W = p.width, H = p.height, MW = splat::me_width(cfg, W), MH = splat::me_height(cfg, H);
    HostRun R;
    const size_t n = (size_t)3 * W * H;
    float *m = R.up(main, n), *s = R.up(second, n), *ed = R.up(e, (size_t)MW * MH);
    if (R.B.failed)
      return -2;
    const dim3 blk(32, 8);
    mvc_sl::blend_mix(grid(W, H, 1, blk), blk, R.lease.s, m, s, W, H, ed, MW, MH, blend_args(cfg));
    return R.down(out, m, n);
  }
}
