// mvtools_gpu (Vulkan) <-> mvtools_nvhw: leases of exportable device buffers for the hardware motion engines and the
// calls into the helper library (loaded next to this library on first use). Host-ordered: the caller's GPU work that
// writes a lease has finished (its stream was waited for) before a run call, and a run call returns when the engine
// has finished. Used by the host code of the encoder motion estimation (mvcuda_nvenc_vec.inl).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "nvhw.h"

namespace mvc_hw
{
  // the grey pictures of one encoder call: 2 * nch pictures of W x H bytes at pic[f * nch + k], pitch bytes per row
  struct EncLease
  {
    uint8_t *pic[6];
    size_t pitch;
    void *priv;
  };

  // the exchange buffer of one optical-flow call: two 8-bit grey pictures (width x height, gray_pitch bytes per row) the
  // Slang kernel writes, and the flow (gw x gh cells of 4 bytes, flow_pitch bytes per row) nvhw writes
  struct OfLease
  {
    uint8_t *gray[2];
    size_t gray_pitch;
    const void *flow;
    size_t flow_pitch;
    int width, height, gw, gh;
    void *priv;
  };

  // 0, or NVHW_UNAVAILABLE (why)
  int nvof_begin(int W, int H, OfLease &l, std::string &why);
  // the grey pictures are complete (the stream that wrote them was waited for); returns when the flow is in the lease
  int nvof_run(OfLease &l, int preset, int sessions, int wait_ms, std::string &err);
  void nvof_end(OfLease &l);
  // 1 when the helper library is there, the device is a CUDA device and the accelerator can make a session
  int nvof_available(std::string &why);

  // 0, or NVHW_UNAVAILABLE (why) / NVHW_FAILED
  int nvenc_begin(int W, int H, int nch, EncLease &l, std::string &why);
  // c.pic is filled from the lease; the other fields come from the caller. gw, gh: the grid of the fields.
  int nvenc_run(EncLease &l, NvhwNvencCall &c, int &gw, int &gh, std::string &err);
  void nvenc_end(EncLease &l);
  // 1 when the helper library is there, the device is a CUDA device and the encoder can make a motion-estimation session
  int nvenc_available(int hevc, std::string &why);

  // users of the engines (mvcuda_nvhw_ref / _unref): the last unref (or the end of a run still in flight then) closes
  // every session, the exchange buffers and the helper library's CUDA context; the next use opens them again
  void ref();
  void unref();
}
