// CudaMAnalyseP (gnsearch1): the names of the one-wave-per-block search kernels and their general entry points, shared
// by the backends.
#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace mvg
{
  // The one-wave-per-block search kernels of CudaMAnalyseP, k_g1_<family>[_p2|_p4][_<layout>][_d][_x2][_16] (the names
  // the host code launches; families plain, bres, fnbr, nbr, top, pgrp, pgrp4), except a frequently used set that stays
  // fixed kernels, are one general entry point per family, parameter list, pel and block layout,
  // k_g1_<family>_g_<l|c|b|e|w>_p<pel>[_x2], with the run-time values (fl) 16-bit, chroma, 4:4:4 and SATD (Vulkan:
  // specialization constants 2..5; CUDA: G1Args fopt bits 4..7).
  // Layouts: none = 16x16 (l without chroma parameters, c with them: chroma or SATD), c / c4 16x16 with chroma 4:2:x /
  // 4:4:4, b / bc / bc4 32x32, e / ec / ec4 8x8, w / wc any geometry. False: not such a name. The family prc (temporal
  // predictor clips) has general entry points only, single: c for 16x16 (luma too), e, and w for the rest.
  inline bool g1_general(const char *name, std::string &gen, uint32_t fl[4])
  {
    static const char *const fams[] = { "plain", "bres", "fnbr", "nbr", "top", "pgrp", "pgrp4", "prc" };
    if (std::strncmp(name, "k_g1_", 5) != 0)
      return false;
    const char *fam = nullptr;
    size_t fn = 0;
    for (const char *f : fams)
    {
      const size_t n = std::strlen(f);
      if (std::strncmp(name + 5, f, n) == 0 && (!name[5 + n] || name[5 + n] == '_'))
      {
        fam = f;
        fn = n;
      }
    }
    if (!fam)
      return false;
    std::vector<std::string> t;
    for (const char *p = name + 5 + fn; *p == '_';)
    {
      const char *e = std::strchr(p + 1, '_');
      t.emplace_back(p + 1, e ? (size_t)(e - p - 1) : std::strlen(p + 1));
      p = e ? e : p + std::strlen(p);
    }
    size_t i = 0;
    int pel = 1;
    if (i < t.size() && (t[i] == "p2" || t[i] == "p4"))
      pel = t[i++][1] - '0';
    std::string lay;
    static const char *const lays[] = { "c", "c4", "b", "bc", "bc4", "e", "ec", "ec4", "w", "wc" };
    for (const char *l : lays)
      if (i < t.size() && t[i] == l)
      {
        lay = t[i++];
        break;
      }
    const bool dct = i < t.size() && t[i] == "d" && ++i;
    const bool x2 = i < t.size() && t[i] == "x2" && ++i;
    const bool w16 = i < t.size() && t[i] == "16" && ++i;
    if (i != t.size())
      return false;
    const bool ch = !lay.empty() && lay.back() != 'b' && lay.back() != 'e' && lay.back() != 'w';
    const bool c4 = !lay.empty() && lay.back() == '4';
    char grp = lay.empty() ? (dct ? 'c' : 'l') : lay[0];
    if (!std::strcmp(fam, "prc"))
      grp = grp == 'l' ? 'c' : grp == 'b' ? 'w' : grp;
    gen = std::string("k_g1_") + fam + "_g_" + grp + "_p" + char('0' + pel) + (x2 ? "_x2" : "");
    fl[0] = w16;
    fl[1] = ch;
    fl[2] = c4;
    fl[3] = dct;
    return true;
  }
}
