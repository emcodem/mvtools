// NVIDIA's optical flow accelerator (NVOFA, Optical Flow SDK through nvofapi64.dll of the driver): the session pool behind
// nvhw's nvof_run. The SDK's CUDA interface only works on buffers it allocates itself, so the caller's pictures are copied
// into the session's input buffers and the flow is copied out of its output buffer (nvhw.cpp).
// SDK: https://github.com/NVIDIA/NVIDIAOpticalFlowSDK
#ifndef NVHW_OFA_H
#define NVHW_OFA_H

#include <cstddef>
#include <cstdint>
#include <string>

#include "nvhw_cu.h"

namespace nvhw_ofa
{
  // One NVOFA session with its buffers for one picture size. in[0] = input frame, in[1] = reference frame; 8-bit grayscale,
  // in_pitch bytes per row. flow: one int16 (x, y) pair per 4 x 4 cell, S10.5 (1/32 pixel), from the input frame into the
  // reference frame; flow_pitch in bytes; gw x gh cells.
  struct Session
  {
    CUdeviceptr in[2] = {};
    size_t in_pitch = 0;
    CUdeviceptr flow = 0;
    size_t flow_pitch = 0;
    int width = 0, height = 0, gw = 0, gh = 0;
    CUstream stream = nullptr; // the copies and the flow run on it
    void *priv = nullptr;
  };

  // A free session of that size and preset (1 fast, 2 medium, 3 slow) from the pool (made on first use). At most `sessions`
  // sessions are open in the process (the largest value any call asked for; no limit until one asks). When the driver
  // refuses a new session and none of this size and preset is open, the call tries again for wait_ms milliseconds, then
  // fails. Context current. nullptr + err when NVOFA is not available.
  Session *acquire(int width, int height, int preset, int sessions, int wait_ms, std::string &err);
  // 1 when the library loads and a small test session can be made, else 0 (reason in err). Context current.
  int available(std::string &err);
  // Flow of in[0] -> in[1] on the session's stream (after the copies queued on it). 0 or an error (err set).
  int execute(Session *s, std::string &err);
  void release(Session *s);
  // Destroys every pooled session; idempotent, thread-safe (context taken inside).
  void shutdown();
}

#endif
