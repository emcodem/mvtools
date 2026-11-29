// MSuper through the host-memory entry of two GPU libraries (mvcuda_super_host), compared plane by plane:
//   vk_super_test <library A> <library B> <in.raw 4:2:2 10 bit> <width> <height> [frame]
// 10-bit (16-bit samples) and 8-bit (the samples shifted down) super frames, pel 1 / 2, both reduction filters.
#include "mvcuda.h"
#include "dyn_lib.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

int main(int argc, char **argv)
{
#ifdef _WIN32
  SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
#endif
  if (argc < 6)
  {
    std::printf("usage: vk_super_test <library A> <library B> <in.raw> <width> <height> [frame]\n");
    return 1;
  }
  void *la = dynlib::open(argv[1]), *lb = dynlib::open(argv[2]);
  auto fa = reinterpret_cast<decltype(&mvcuda_super_host)>(dynlib::symbol(la, "mvcuda_super_host"));
  auto fb = reinterpret_cast<decltype(&mvcuda_super_host)>(dynlib::symbol(lb, "mvcuda_super_host"));
  auto dims = reinterpret_cast<decltype(&mvcuda_super_plane_dims)>(dynlib::symbol(la, "mvcuda_super_plane_dims"));
  if (!fa || !fb || !dims)
  {
    std::printf("cannot load the libraries\n");
    return 1;
  }
  const int W = std::atoi(argv[4]), H = std::atoi(argv[5]), f0 = argc > 6 ? std::atoi(argv[6]) : 10;
  const size_t ny = (size_t)W * H, fbytes = 2 * (ny + ny);
  std::vector<uint16_t> fr(fbytes / 2);
  FILE *f = std::fopen(argv[3], "rb");
#ifdef _WIN32
  if (!f || _fseeki64(f, (long long)f0 * fbytes, SEEK_SET) || std::fread(fr.data(), 2, fr.size(), f) != fr.size())
#else
  if (!f || fseeko(f, (off_t)f0 * fbytes, SEEK_SET) || std::fread(fr.data(), 2, fr.size(), f) != fr.size())
#endif
    return 1;
  std::fclose(f);
  int failed = 0;
  for (int bits : { 10, 8 })
    for (int pel : { 1, 2 })
      for (int rf : { 2, 4 })
      {
        MvCudaSuperParams p = { W, H, 2, 1, 16, 16, pel, 5, bits, 1, rf, 2 };
        // source planes: 16-bit samples for 10 bit, bytes for 8 bit
        std::vector<uint8_t> src8(fbytes / 2);
        for (size_t i = 0; i < src8.size(); i++)
          src8[i] = (uint8_t)(fr[i] >> 2);
        const void *src[3];
        int pitch[3];
        const size_t cs = ny / 2;
        if (bits > 8)
        {
          src[0] = fr.data(); src[1] = fr.data() + ny; src[2] = fr.data() + ny + cs;
          pitch[0] = 2 * W; pitch[1] = pitch[2] = W;
        }
        else
        {
          src[0] = src8.data(); src[1] = src8.data() + ny; src[2] = src8.data() + ny + cs;
          pitch[0] = W; pitch[1] = pitch[2] = W / 2;
        }
        std::vector<std::vector<uint16_t>> A, B;
        std::vector<void *> oa(MVCUDA_MAX_LEVELS * 3 * MVCUDA_MAX_SUB, nullptr), ob = oa;
        for (int l = 0; l < p.levels; l++)
          for (int c = 0; c < 3; c++)
          {
            MvCudaPlaneDims d;
            dims(&p, l, c, &d);
            const int nsub = l == 0 ? pel * pel : 1;
            for (int s = 0; s < nsub; s++)
            {
              A.emplace_back((size_t)d.ew * d.eh, 0);
              B.emplace_back((size_t)d.ew * d.eh, 0);
            }
          }
        size_t k = 0; // the output pointers, once A and B are complete

        for (int l = 0; l < p.levels; l++)
          for (int c = 0; c < 3; c++)
            for (int s = 0; s < (l == 0 ? pel * pel : 1); s++, k++)
            {
              oa[(l * 3 + c) * MVCUDA_MAX_SUB + s] = A[k].data();
              ob[(l * 3 + c) * MVCUDA_MAX_SUB + s] = B[k].data();
            }
        const int ra = fa(&p, src, pitch, oa.data()), rb = fb(&p, src, pitch, ob.data());
        size_t diff = 0, total = 0;
        for (size_t i = 0; i < A.size(); i++)
        {
          total += A[i].size();
          for (size_t j = 0; j < A[i].size(); j++)
            diff += A[i][j] != B[i][j];
        }
        std::printf("super %2d bit pel %d rfilter %d: rc %d / %d, %zu planes, %zu of %zu samples differ\n", bits, pel, rf,
          ra, rb, A.size(), diff, total);
        failed += ra || rb || diff;
      }
  std::printf("%d failed\n", failed);
  return failed;
}
