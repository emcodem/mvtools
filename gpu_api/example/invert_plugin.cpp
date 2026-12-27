// ExampleGpuInvert(clip): inverts all planes on the GPU. A complete AviSynth+ plugin on mvgpu_frames.h, as a pattern for
// other ones: it is built without any part of mvtools but the two headers of gpu_api, and works in one chain with
// mvtools' Cuda* filters without a copy of the picture to the CPU.
// Input: normal frames or GPU frames; output: GPU frames (CudaDownload makes normal ones).
#include "invert_spv.h"
#include "mvgpu_helper.hpp"

#include "avisynth.h"

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <string>

namespace
{
  const int g_planes[3] = { PLANAR_Y, PLANAR_U, PLANAR_V };

  struct Push // as in invert.slang
  {
    uint64_t src, dst;
    uint32_t src_pitch, dst_pitch, width, height, max_value;
  };

  bool make_format(const VideoInfo &vi, MvgpuFormat &f)
  {
    f = {};
    if (!vi.IsPlanar() || !(vi.IsYUV() || vi.IsY()) || vi.IsYUVA() || vi.ComponentSize() > 2 || vi.IsFloat16())
      return false;
    f.width = vi.width;
    f.height = vi.height;
    f.planes = vi.IsY() ? 1 : 3;
    f.bits = vi.BitsPerComponent();
    f.bytes = vi.ComponentSize();
    if (f.planes == 3)
    {
      f.sub_x = vi.GetPlaneWidthSubsampling(PLANAR_U);
      f.sub_y = vi.GetPlaneHeightSubsampling(PLANAR_U);
    }
    return true;
  }

  class GpuInvert : public GenericVideoFilter
  {
    const MvgpuApi *api = nullptr;
    MvgpuFormat fmt = {};
    uint64_t producer = 0;
    VkDevice dev = VK_NULL_HANDLE;
    PFN_vkCmdBindPipeline CmdBindPipeline = nullptr;
    PFN_vkCmdPushConstants CmdPushConstants = nullptr;
    PFN_vkCmdDispatch CmdDispatch = nullptr;
    PFN_vkDestroyPipeline DestroyPipeline = nullptr;
    PFN_vkDestroyPipelineLayout DestroyPipelineLayout = nullptr;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    uint64_t pipeline = 0;

    // "" or what failed
    std::string make_pipeline()
    {
      MvgpuDevice d = {};
      d.size = sizeof d;
      if (api->device_info(&d))
        return api->reason();
      dev = (VkDevice)d.device;
      const auto get = (PFN_vkGetInstanceProcAddr)d.get_instance_proc_addr;
      const auto load = [&](auto &fn, const char *name) { fn = (std::decay_t<decltype(fn)>)get((VkInstance)d.instance, name); };
      PFN_vkCreatePipelineLayout CreatePipelineLayout;
      PFN_vkCreateShaderModule CreateShaderModule;
      PFN_vkDestroyShaderModule DestroyShaderModule;
      load(CreatePipelineLayout, "vkCreatePipelineLayout");
      load(CreateShaderModule, "vkCreateShaderModule");
      load(DestroyShaderModule, "vkDestroyShaderModule");
      load(CmdBindPipeline, "vkCmdBindPipeline");
      load(CmdPushConstants, "vkCmdPushConstants");
      load(CmdDispatch, "vkCmdDispatch");
      load(DestroyPipeline, "vkDestroyPipeline");
      load(DestroyPipelineLayout, "vkDestroyPipelineLayout");

      const VkPushConstantRange pr{ VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push) };
      VkPipelineLayoutCreateInfo li{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
      li.pushConstantRangeCount = 1;
      li.pPushConstantRanges = &pr;
      if (CreatePipelineLayout(dev, &li, nullptr, &layout) != VK_SUCCESS)
        return "no pipeline layout";
      VkShaderModuleCreateInfo si{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
      si.codeSize = fmt.bytes == 1 ? sizeof invert8_spv : sizeof invert16_spv;
      si.pCode = fmt.bytes == 1 ? invert8_spv : invert16_spv;
      VkShaderModule sm;
      if (CreateShaderModule(dev, &si, nullptr, &sm) != VK_SUCCESS)
        return "no shader module";
      VkComputePipelineCreateInfo ci{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
      ci.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
      ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
      ci.stage.module = sm;
      ci.stage.pName = fmt.bytes == 1 ? "invert8" : "invert16";
      ci.layout = layout;
      const int rc = api->create_compute_pipelines(1, &ci, &pipeline); // never vkCreateComputePipelines itself
      DestroyShaderModule(dev, sm, nullptr);
      return rc ? "no pipeline" : "";
    }

    static int record(void *user, void *command_buffer, int32_t, const MvgpuImage *const *in, const MvgpuImage *out)
    {
      const GpuInvert &f = *(const GpuInvert *)user;
      const VkCommandBuffer cb = (VkCommandBuffer)command_buffer;
      f.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, (VkPipeline)f.pipeline);
      for (int p = 0; p < out->format.planes; p++)
      {
        const MvgpuPlane &s = in[0]->plane[p], &d = out->plane[p];
        const uint32_t bytes = (uint32_t)out->format.bytes;
        const Push push{ s.address, d.address, s.pitch / bytes, d.pitch / bytes, d.width, d.height, (1u << out->format.bits) - 1 };
        f.CmdPushConstants(cb, f.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
        f.CmdDispatch(cb, (d.width + 7) / 8, (d.height + 7) / 8, 1); // the planes do not depend on each other: no barrier
      }
      return 0;
    }

    // host frame n of the input as a GPU frame
    int input(const PVideoFrame &src, int n, MvgpuFrame &f) const
    {
      const int r = api->frame_read(src->GetReadPtr(PLANAR_Y), src->GetRowSize(PLANAR_Y), &f);
      if (r != 0)
        return r == 1 ? 0 : r;
      const void *ptr[3] = {};
      ptrdiff_t pitch[3] = {};
      for (int p = 0; p < fmt.planes; p++)
      {
        ptr[p] = src->GetReadPtr(g_planes[p]);
        pitch[p] = src->GetPitch(g_planes[p]);
      }
      return api->upload(&fmt, ptr, pitch, api->picture_key((IClip *)(void *)child, n), 0, 0, &f);
    }

    int make(int n, const PVideoFrame &src, IScriptEnvironment *env, MvgpuFrame &out)
    {
      MvgpuFrame in;
      if (const int rc = input(src, n, in))
        return rc;
      MvgpuRun r = {};
      r.size = sizeof r;
      r.in = &in;
      r.n_in = 1;
      r.out_format = &fmt;
      r.producer = producer;
      r.number = n;
      r.record = record;
      r.user = this;
      return mvgpu::run(api, r, &out, [&](int, MvgpuFrame &f) {
        return f.producer ? api->remake(&f, env, &f) : input(src, n, f);
      });
    }

    // the library wants frame n again
    static int remake(void *user, int32_t n, void *env, MvgpuFrame *out)
    {
      GpuInvert &f = *(GpuInvert *)user;
      return f.make(n, f.child->GetFrame(n, (IScriptEnvironment *)env), (IScriptEnvironment *)env, *out);
    }

    void release()
    {
      if (producer)
        api->producer_destroy(producer); // first: no remake call after it
      if (pipeline)
        DestroyPipeline(dev, (VkPipeline)pipeline, nullptr);
      if (layout)
        DestroyPipelineLayout(dev, layout, nullptr);
    }

  public:
    GpuInvert(PClip c, IScriptEnvironment *env) : GenericVideoFilter(c)
    {
      std::string why;
      if (!(api = mvgpu::api(&why)))
        env->ThrowError("ExampleGpuInvert: %s", env->SaveString(why.c_str()));
      if (!make_format(vi, fmt) || !api->format_ok(&fmt))
        env->ThrowError("ExampleGpuInvert: needs planar Y or YUV, 8 to 16 bit");
      why = make_pipeline();
      if (why.empty() && !(producer = api->producer_create(remake, this)))
        why = "no producer";
      if (!why.empty())
      {
        release();
        env->ThrowError("ExampleGpuInvert: %s", env->SaveString(why.c_str()));
      }
    }
    ~GpuInvert() { release(); }

    PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment *env) override
    {
      const PVideoFrame src = child->GetFrame(n, env);
      MvgpuFrame out;
      if (const int rc = make(n, src, env, out))
        env->ThrowError("ExampleGpuInvert: frame %d failed (%d)", n, rc);
      PVideoFrame dst = env->NewVideoFrameP(vi, const_cast<PVideoFrame *>(&src));
      api->frame_write(dst->GetWritePtr(PLANAR_Y), dst->GetRowSize(PLANAR_Y), &out);
      return dst;
    }

    int __stdcall SetCacheHints(int hints, int) override { return hints == CACHE_GET_MTMODE ? MT_NICE_FILTER : 0; }

    static AVSValue __cdecl create(AVSValue args, void *, IScriptEnvironment *env)
    {
      return new GpuInvert(args[0].AsClip(), env);
    }
  };
}

const AVS_Linkage *AVS_linkage = nullptr;

#ifdef _WIN32
extern "C" __declspec(dllexport)
#else
extern "C" __attribute__((visibility("default")))
#endif
const char *__stdcall AvisynthPluginInit3(IScriptEnvironment *env, const AVS_Linkage *const vectors)
{
  AVS_linkage = vectors;
  env->AddFunction("ExampleGpuInvert", "c", GpuInvert::create, nullptr);
  return "Example of a plugin that works on the GPU frames of mvtools";
}
