// SplatFps stage by stage through the host-memory test entries of two GPU libraries (mvcuda_splat_*_host): the same
// inputs (luma of raw 4:2:2 10-bit frames), outputs compared; library B also runs every stage twice (determinism).
//   vk_stage_test <library A> <library B> <in.raw> <width> <height> [frame] [exact 0/1]
// Prints per stage: elements, max |A - B|, share beyond 1e-3 relative, and B against B.
#include "mvcuda.h"
#include "dyn_lib.h"
#include "../../../splatfps/core/splat_config.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace
{
  struct Lib
  {
    decltype(&mvcuda_splat_me_picture_host) me_picture;
    decltype(&mvcuda_splat_pcorr_host) pcorr;
    decltype(&mvcuda_splat_errors_host) errors;
    decltype(&mvcuda_splat_refine_host) refine;
    decltype(&mvcuda_splat_fields_luma_host) fields_luma;
    decltype(&mvcuda_splat_build_host) build;
    bool load(const char *path)
    {
      void *l = dynlib::open(path);
      if (!l)
        return false;
#define L(m, n) m = reinterpret_cast<decltype(m)>(dynlib::symbol(l, n))
      L(me_picture, "mvcuda_splat_me_picture_host");
      L(pcorr, "mvcuda_splat_pcorr_host");
      L(errors, "mvcuda_splat_errors_host");
      L(refine, "mvcuda_splat_refine_host");
      L(fields_luma, "mvcuda_splat_fields_luma_host");
      L(build, "mvcuda_splat_build_host");
#undef L
      return me_picture && pcorr && errors && refine && fields_luma && build;
    }
  };

  void cmp(const char *what, const std::vector<float> &a, const std::vector<float> &b, const std::vector<float> &b2)
  {
    auto stat = [&](const std::vector<float> &x, const std::vector<float> &y, double &mx, double &share) {
      mx = 0;
      size_t bad = 0;
      for (size_t i = 0; i < x.size(); i++)
      {
        const double d = std::fabs((double)x[i] - y[i]);
        if (std::isnan(x[i]) != std::isnan(y[i]) || d > mx)
          mx = std::isnan(d) ? 1e30 : std::max(mx, d);
        bad += d > 1e-3 * std::max(1.0, std::fabs((double)y[i]));
      }
      share = x.empty() ? 0 : 100.0 * bad / x.size();
    };
    double m1, s1, m2, s2;
    stat(a, b, m1, s1);
    stat(b, b2, m2, s2);
    std::printf("%-26s %10zu  A-B max %-10.4g >1e-3 %8.4f %%   B-B max %-10.4g >1e-3 %8.4f %%\n", what, a.size(), m1, s1,
      m2, s2);
  }
}

int main(int argc, char **argv)
{
#ifdef _WIN32
  SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
#endif
  if (argc < 6)
  {
    std::printf("usage: vk_stage_test <library A> <library B> <in.raw> <width> <height> [frame] [exact]\n");
    return 1;
  }
  Lib A, B;
  if (!A.load(argv[1]) || !B.load(argv[2]))
  {
    std::printf("cannot load the libraries\n");
    return 1;
  }
  const int W = std::atoi(argv[4]), H = std::atoi(argv[5]), f0 = argc > 6 ? std::atoi(argv[6]) : 10;
  const int exact = argc > 7 ? std::atoi(argv[7]) : 0;
  const size_t ny = (size_t)W * H, fbytes = 2 * (ny + ny);
  std::vector<float> y[4], pic[2];
  FILE *f = std::fopen(argv[3], "rb");
  if (!f)
    return 1;
  for (int k = 0; k < 4; k++)
  {
    std::vector<uint16_t> fr(fbytes / 2);
#ifdef _WIN32
    _fseeki64(f, (long long)(f0 - 1 + k) * fbytes, SEEK_SET);
#else
    fseeko(f, (off_t)(f0 - 1 + k) * fbytes, SEEK_SET);
#endif
    if (std::fread(fr.data(), 2, fr.size(), f) != fr.size())
      return 1;
    y[k].resize(ny);
    for (size_t i = 0; i < ny; i++)
      y[k][i] = ((float)fr[i] - 512.0f) / 4.0f;
    if (k == 1 || k == 2)
    {
      // 4:4:4 picture: luma, chroma doubled horizontally (enough for a build test)
      auto &p = pic[k - 1];
      p.resize(3 * ny);
      std::memcpy(p.data(), y[k].data(), sizeof(float) * ny);
      for (int c = 0; c < 2; c++)
        for (int r = 0; r < H; r++)
          for (int x = 0; x < W; x++)
            p[(size_t)(c + 1) * ny + (size_t)r * W + x] =
              ((float)fr[ny + (size_t)c * (ny / 2) + (size_t)r * (W / 2) + x / 2] - 512.0f) / 4.0f;
    }
  }
  std::fclose(f);
  const splat::Config cfg = splat::config_for_size(W, H);
  const int mw = splat::me_width(cfg, W), mh = splat::me_height(cfg, H);
  const size_t np = (size_t)mw * mh;
  const int nc = splat::pcorr_ncand(cfg, mw, mh);
  MvCudaSplatParams p = { W, H, exact, nullptr, 10, 1, 0, 0 };
  std::printf("%dx%d, ME grid %dx%d, %d candidates, exact %d\n", W, H, mw, mh, nc, exact);

  auto run3 = [&](const char *what, auto fn, size_t n) {
    std::vector<float> a(n), b(n), b2(n);
    const int ra = fn(A, a.data()), rb = fn(B, b.data()), rb2 = fn(B, b2.data());
    if (ra || rb || rb2)
      std::printf("%-26s rc %d %d %d\n", what, ra, rb, rb2);
    cmp(what, a, b, b2);
    return a;
  };
  // ME pictures from A (inputs of the later stages, the same for both)
  std::vector<float> Ap[3], Bp[3];
  for (int k = 0; k < 3; k++)
  {
    Ap[k] = run3(("me_picture A " + std::to_string(k)).c_str(),
      [&](Lib &L, float *o) { return L.me_picture(&p, y[k].data(), 0, o); }, np);
    Bp[k] = run3(("me_picture B " + std::to_string(k)).c_str(),
      [&](Lib &L, float *o) { return L.me_picture(&p, y[k].data(), 1, o); }, np);
  }
  const std::vector<float> cands = run3("pcorr cands", [&](Lib &L, float *o) {
    return L.pcorr(&p, Bp[1].data(), Bp[2].data(), o, nullptr, nullptr); }, 2 * np * nc);
  run3("pcorr hp", [&](Lib &L, float *o) {
    std::vector<float> c(2 * np * nc);
    return L.pcorr(&p, Bp[1].data(), Bp[2].data(), c.data(), o, nullptr); }, np);
  run3("errors", [&](Lib &L, float *o) {
    return L.errors(&p, Ap[1].data(), Ap[2].data(), cands.data(), nc, o); }, np * (nc + 1));
  run3("refine", [&](Lib &L, float *o) {
    return L.refine(&p, Ap[1].data(), Ap[2].data(), cands.data(), nc, 0, o); }, 2 * np * nc);
  std::vector<float> fwd = run3("fields_luma fwd", [&](Lib &L, float *o) {
    std::vector<float> bw(4 * np);
    return L.fields_luma(&p, y[0].data(), y[1].data(), y[2].data(), o, bw.data(), nullptr); }, 4 * np);
  std::vector<float> bwd = run3("fields_luma bwd", [&](Lib &L, float *o) {
    std::vector<float> fw(4 * np);
    return L.fields_luma(&p, y[1].data(), y[2].data(), y[3].data(), fw.data(), o, nullptr); }, 4 * np);
  run3("build", [&](Lib &L, float *o) {
    return L.build(&p, pic[0].data(), pic[1].data(), fwd.data(), bwd.data(), 0.5f, o); }, 3 * ny);
  return 0;
}
