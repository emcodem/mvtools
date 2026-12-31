// Host launcher of the Slang Merge kernel (see mvcuda_temporal_slang.h), written against the mvg launch layer
#include "mvcuda_temporal_slang.h"

#include <cstdint>

#include "mvg.h"

namespace mvc_slang_tm
{
  using namespace mvc_tm;

  namespace
  {
    // the Slang struct MgPlane (48 bytes)
    struct MgPlane { int off, pitch_a, pitch_b, pitch_d, width, height, mode, tail, pad[4]; };
    // the Slang struct BdPlane (48 bytes)
    struct BdPlane { int src, src_pitch, dst, dst_pitch, left, top, rows, words; unsigned fill; int pad[3]; };
  }

  void borders(const BordersParams &prm, int planes, dim3 grid, cudaStream_t st)
  {
    BdPlane pl[3] = {};
    for (int p = 0; p < planes; p++)
      pl[p] = { prm.src_off[p], prm.src_pitch[p], prm.dst_off[p], prm.dst_pitch[p], prm.left[p], prm.top[p], prm.rows[p],
        prm.words[p], prm.fill[p], {} };
    mvg::Args a;
    a.ro("a", (const unsigned *)prm.src).rw("d", (unsigned *)prm.dst).val("pl", pl);
    mvg::dispatch(MVG_KERNEL(k_mg_borders), grid, dim3(128), st, a);
  }

  void merge(const MergeParams &prm, int planes, int bps, dim3 grid, int weight_i, int invweight_i, int bits,
    cudaStream_t st)
  {
    // a, b and dst have one format: the same plane offsets from their first plane
    MgPlane pl[3] = {};
    for (int p = 0; p < 3; p++)
    {
      const int s = p < planes ? p : 0;
      pl[p] = { (int)(((const char *)prm.a[s] - (const char *)prm.a[0]) / bps), (int)prm.pitch_a[s], (int)prm.pitch_b[s],
        (int)prm.pitch_d[s], prm.width[s], prm.height[s], prm.mode[s], prm.tail[s], {} };
    }
    mvg::Args a;
    a.ro("a", (const uint8_t *)prm.a[0]).ro("aw", (const unsigned *)prm.a[0]).ro("b", (const uint8_t *)prm.b[0])
      .ro("bw", (const unsigned *)prm.b[0]).rw("d", (uint8_t *)prm.dst[0]).rw("dw", (unsigned *)prm.dst[0]).val("pl", pl)
      .val("weight_i", weight_i).val("invweight_i", invweight_i).val("bits", bits);
    mvg::dispatch(bps == 1 ? MVG_KERNEL(k_mg_merge_u8) : MVG_KERNEL(k_mg_merge_u16), grid, dim3(128), st, a);
  }
}
