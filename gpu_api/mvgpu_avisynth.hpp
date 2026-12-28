// Optional C++17 helper for AviSynth+ plugins that use mvgpu_frames.h: clip formats, planes and the frame mark. Include
// avisynth.h (AviSynth+, interface V8 or newer) before it.
#ifndef MVGPU_AVISYNTH_HPP
#define MVGPU_AVISYNTH_HPP

#include "mvgpu_frames.h"

namespace mvgpu
{
  // The format of a clip. False for a clip without video. Whether GPU frames can have it: MvgpuApi::format_ok (it says no
  // only to rows too short for the frame mark). A plugin still has to refuse the formats its shaders do not handle.
  inline bool format_of(const VideoInfo &vi, MvgpuFormat &f)
  {
    f = {};
    if (!vi.HasVideo())
      return false;
    f.width = vi.width;
    f.height = vi.height;
    f.planes = 1;
    f.color = vi.IsRGB() ? MVGPU_COLOR_RGB : MVGPU_COLOR_YUV;
    f.bits = vi.BitsPerComponent();
    f.bytes = vi.ComponentSize();
    if (vi.IsYUY2())
      f.packing = MVGPU_PACKING_YUY2;
    else if (!vi.IsPlanar())
      f.packing = vi.NumComponents() == 4 ? MVGPU_PACKING_BGRA : MVGPU_PACKING_BGR;
    else
    {
      // 16 bit float (half) is sample type 3 of pixel_type; older versions of avisynth.h have no name for it
      if (f.bytes == 4 || ((vi.pixel_type >> 16) & 7) == 3)
        f.sample_type = MVGPU_SAMPLE_FLOAT;
      f.planes = vi.IsY() ? 1 : vi.IsYUVA() || vi.IsPlanarRGBA() ? 4 : 3;
      if (f.planes >= 3 && !vi.IsRGB())
      {
        f.sub_x = vi.GetPlaneWidthSubsampling(PLANAR_U);
        f.sub_y = vi.GetPlaneHeightSubsampling(PLANAR_U);
      }
    }
    return true;
  }

  // AviSynth's name of plane p of the format, for GetReadPtr, GetWritePtr, GetPitch and GetRowSize
  inline int plane_id(const MvgpuFormat &f, int p)
  {
    const bool rgb = f.color == MVGPU_COLOR_RGB && f.planes >= 3;
    switch (p)
    {
    case 1: return rgb ? PLANAR_G : PLANAR_U;
    case 2: return rgb ? PLANAR_B : PLANAR_V;
    case 3: return PLANAR_A;
    default: return rgb ? PLANAR_R : PLANAR_Y; // (also the only plane of packed formats)
    }
  }

  // MvgpuApi::frame_read of a host frame of the format f
  inline int read_mark(const MvgpuApi *a, const MvgpuFormat &f, const PVideoFrame &v, MvgpuFrame &out)
  {
    const int id = plane_id(f, 0);
    return a->frame_read(v->GetReadPtr(id), (size_t)v->GetRowSize(id), &out);
  }

  // MvgpuApi::frame_write to a new host frame of the format of g
  inline int write_mark(const MvgpuApi *a, PVideoFrame &v, const MvgpuFrame &g)
  {
    const int id = plane_id(g.format, 0);
    return a->frame_write(v->GetWritePtr(id), (size_t)v->GetRowSize(id), &g);
  }

  // The number of a script environment for producer_create and remake, 0: no mvtools plugin and none with mark_environment
  // is loaded in it. A process can have several environments; env itself is no name for one, under Prefetch every thread
  // has its own pointer. Call it once, in the filter's constructor, and keep the number: AviSynth+ sends calls on env to the
  // environment of the running worker thread, so in GetFrame it can be that of an outer script that reads this one.
  inline uint64_t environment_id(IScriptEnvironment *env)
  {
    try
    {
      const AVSValue v = env->GetVar(MVGPU_ENVIRONMENT_VAR);
      return v.IsString() ? (uint64_t)(size_t)v.AsString() : 0;
    }
    catch (...)
    {
      return 0;
    }
  }
  // Gives the environment its number, unless it has one. Call it in AvisynthPluginInit3.
  inline void mark_environment(IScriptEnvironment *env)
  {
    if (!environment_id(env))
      env->SetGlobalVar(MVGPU_ENVIRONMENT_VAR, env->SaveString("mvtools"));
  }

  // MvgpuApi::upload of a normal host frame of the format f
  inline int upload(const MvgpuApi *a, const MvgpuFormat &f, const PVideoFrame &v, uint64_t key, uint64_t producer, int number,
    MvgpuFrame &out)
  {
    const void *ptr[4] = {};
    ptrdiff_t pitch[4] = {};
    for (int p = 0; p < f.planes; p++)
    {
      ptr[p] = v->GetReadPtr(plane_id(f, p));
      pitch[p] = v->GetPitch(plane_id(f, p));
    }
    return a->upload(&f, ptr, pitch, key, producer, number, &out);
  }
}

#endif
