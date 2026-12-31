// GPU frames (token frames) as input of the CPU filters: the picture is brought to host memory before it is read.
#pragma once

#include "gpu_input.h"

namespace splat
{
  // f, frame n of a clip of format vi, with its pixels in host memory. A normal frame is returned as it is, without
  // loading the GPU library. A token frame gives a new frame with f's properties and the pixels of the device frame (one
  // evicted from GPU memory is made again by its producer). env_id: gpuin::environment_id of the filter, name: the
  // filter, for errors
  inline PVideoFrame host_frame(PVideoFrame f, const VideoInfo &vi, int n, unsigned long long env_id,
    IScriptEnvironment *env, const char *name)
  {
    MvCudaTokenHeader h;
    if (!gpuin::read_token(f, vi, h))
      return f;
    const gpuin::GpuLib &lib = gpuin::gpu_lib();
    if (!lib.ok)
      env->ThrowError("%s: frame %d is a GPU frame and cannot be read: %s", name, n, lib.why.c_str());
    MvCudaFrameFormat fmt;
    if (!gpuin::make_format(vi, fmt) || !gpuin::same_format(h.format, fmt))
      env->ThrowError("%s: frame %d is a GPU frame of another format than the clip", name, n);
    PVideoFrame dst = env->NewVideoFrameP(vi, &f);
    void *ptr[3];
    int pitch[3];
    for (int p = 0; p < 3; p++)
    {
      ptr[p] = dst->GetWritePtr(gpuin::g_planes[p]);
      pitch[p] = dst->GetPitch(gpuin::g_planes[p]);
    }
    const int rc = gpuin::download_token(h, ptr, pitch, env, env_id);
    if (rc)
      env->ThrowError("%s: frame %d could not be read from the GPU (error %d)%s", name, n, rc, gpuin::why_not_read(rc));
    return dst;
  }
}
