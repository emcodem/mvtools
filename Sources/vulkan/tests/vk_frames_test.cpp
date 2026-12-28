// vk_frames_test <library>: the interface for other plugins (gpu_api/mvgpu_frames.h), used the way such a plugin uses
// it: through that header, the Vulkan headers and nothing else of mvtools. Exits with the number of failed checks.
#include "mvgpu_helper.hpp"
#include "example/invert_spv.h"

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <atomic>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace
{
  std::atomic<int> failed{ 0 };
  void check(bool ok, const char *what)
  {
    std::printf("%s %s\n", ok ? "pass" : "FAIL", what);
    if (!ok)
      failed++;
  }

  const MvgpuApi *a;
  MvgpuDevice dev = {};
  PFN_vkCmdCopyBuffer CmdCopyBuffer;
  PFN_vkCmdBindPipeline CmdBindPipeline;
  PFN_vkCmdPushConstants CmdPushConstants;
  PFN_vkCmdDispatch CmdDispatch;
  VkPipelineLayout layout;
  uint64_t pipes[2];

  struct Push
  {
    uint64_t src, dst;
    uint32_t src_pitch, dst_pitch, width, height, max_value;
  };

  int samples(const MvgpuFormat &f) { return f.packing ? f.packing + 1 : 1; } // per pixel and plane

  // a host picture with pitches the GPU frame does not have
  struct Host
  {
    MvgpuFormat f;
    std::vector<uint8_t> d[4];
    ptrdiff_t pitch[4] = {};
    const void *rd[4] = {};
    void *wr[4] = {};
    int w(int p) const { return (p == 1 || p == 2 ? f.width >> f.sub_x : f.width) * samples(f); } // samples per row
    int h(int p) const { return p == 1 || p == 2 ? f.height >> f.sub_y : f.height; }
    Host(const MvgpuFormat &fmt, unsigned seed, int pad) : f(fmt)
    {
      for (int p = 0; p < f.planes; p++)
      {
        pitch[p] = w(p) * f.bytes + pad * f.bytes;
        d[p].resize((size_t)pitch[p] * h(p));
        for (size_t i = 0; i < d[p].size(); i++)
        {
          seed = seed * 1664525u + 1013904223u;
          d[p][i] = (uint8_t)(seed >> 24);
          if (f.bytes == 2 && (i & 1) && f.sample_type == MVGPU_SAMPLE_UINT)
            d[p][i] &= (uint8_t)((1 << (f.bits - 8)) - 1);
        }
        rd[p] = wr[p] = d[p].data();
      }
    }
    int64_t at(int p, int x, int y) const
    {
      const uint8_t *r = &d[p][(size_t)y * pitch[p]];
      int64_t v = 0;
      for (int b = f.bytes; b-- > 0;)
        v = v << 8 | r[f.bytes * x + b];
      return v;
    }
    // this == (inverted ? max - o : o)
    bool is(const Host &o, bool inverted) const
    {
      const int64_t m = (1ll << f.bits) - 1;
      for (int p = 0; p < f.planes; p++)
        for (int y = 0; y < h(p); y++)
          for (int x = 0; x < w(p); x++)
            if (at(p, x, y) != (inverted ? m - o.at(p, x, y) : o.at(p, x, y)))
              return false;
      return true;
    }
  };

  MvgpuFormat format(int w, int h, int bits, int sx, int sy, int planes)
  {
    MvgpuFormat f = {};
    f.width = w;
    f.height = h;
    f.planes = planes;
    f.bits = bits;
    f.bytes = bits > 8 ? 2 : 1;
    f.sub_x = sx;
    f.sub_y = sy;
    return f;
  }

  MvgpuFormat other(MvgpuFormat f, int color, int sample_type, int packing)
  {
    f.color = color;
    f.sample_type = sample_type;
    f.packing = packing;
    f.bytes = f.bits > 16 ? 4 : f.bits > 8 ? 2 : 1;
    return f;
  }

  bool planes_ok(const MvgpuImage &m)
  {
    bool ok = true;
    for (int p = 0; p < m.format.planes; p++)
    {
      const MvgpuPlane &q = m.plane[p];
      ok = ok && q.buffer && q.address && q.offset % 256 == 0 && q.pitch >= q.width * (uint32_t)(m.format.bytes * samples(m.format)) &&
        q.pitch % m.format.bytes == 0 && q.size >= (uint64_t)q.pitch * q.height && q.size % 16 == 0;
    }
    return ok;
  }

  int rec_copy(void *, void *cb, int32_t n, const MvgpuImage *const *in, const MvgpuImage *out)
  {
    const MvgpuImage &s = *in[n - 1];
    if (!planes_ok(s) || !planes_ok(*out))
      return 7;
    for (int p = 0; p < out->format.planes; p++)
      for (uint32_t y = 0; y < out->plane[p].height; y++) // by rows: the pitches may differ
      {
        const VkBufferCopy c{ s.plane[p].offset + (uint64_t)y * s.plane[p].pitch,
          out->plane[p].offset + (uint64_t)y * out->plane[p].pitch, out->plane[p].width * (uint64_t)(out->format.bytes * samples(out->format)) };
        CmdCopyBuffer((VkCommandBuffer)cb, (VkBuffer)s.plane[p].buffer, (VkBuffer)out->plane[p].buffer, 1, &c);
      }
    return 0;
  }
  int rec_invert(void *, void *cb, int32_t, const MvgpuImage *const *in, const MvgpuImage *out)
  {
    const uint32_t b = (uint32_t)out->format.bytes;
    CmdBindPipeline((VkCommandBuffer)cb, VK_PIPELINE_BIND_POINT_COMPUTE, (VkPipeline)pipes[b - 1]);
    for (int p = 0; p < out->format.planes; p++)
    {
      const MvgpuPlane &s = in[0]->plane[p], &d = out->plane[p];
      const uint32_t w = d.width * samples(out->format);
      const Push push{ s.address, d.address, s.pitch / b, d.pitch / b, w, d.height, (1u << out->format.bits) - 1 };
      CmdPushConstants((VkCommandBuffer)cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
      CmdDispatch((VkCommandBuffer)cb, (w + 7) / 8, (d.height + 7) / 8, 1);
    }
    return 0;
  }

  int go(const MvgpuFrame *in, int n, const MvgpuFormat *f, MvgpuRecordFn fn, void *user, MvgpuFrame *out,
    uint64_t producer = 0, int number = 0)
  {
    MvgpuRun r = {};
    r.size = sizeof r;
    r.in = in;
    r.n_in = n;
    r.out_format = f;
    r.record = fn;
    r.user = user;
    r.producer = producer;
    r.number = number;
    return a->run(&r, out);
  }

  bool make_pipelines()
  {
    const auto get = (PFN_vkGetInstanceProcAddr)dev.get_instance_proc_addr;
    const auto load = [&](auto &fn, const char *name) { fn = (std::decay_t<decltype(fn)>)get((VkInstance)dev.instance, name); };
    load(CmdCopyBuffer, "vkCmdCopyBuffer");
    load(CmdBindPipeline, "vkCmdBindPipeline");
    load(CmdPushConstants, "vkCmdPushConstants");
    load(CmdDispatch, "vkCmdDispatch");
    PFN_vkCreatePipelineLayout CreatePipelineLayout;
    PFN_vkCreateShaderModule CreateShaderModule;
    PFN_vkDestroyShaderModule DestroyShaderModule;
    load(CreatePipelineLayout, "vkCreatePipelineLayout");
    load(CreateShaderModule, "vkCreateShaderModule");
    load(DestroyShaderModule, "vkDestroyShaderModule");
    const VkDevice d = (VkDevice)dev.device;
    const VkPushConstantRange pr{ VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push) };
    VkPipelineLayoutCreateInfo li{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    li.pushConstantRangeCount = 1;
    li.pPushConstantRanges = &pr;
    if (CreatePipelineLayout(d, &li, nullptr, &layout) != VK_SUCCESS)
      return false;
    VkComputePipelineCreateInfo ci[2] = {};
    VkShaderModule sm[2] = {};
    for (int i = 0; i < 2; i++)
    {
      VkShaderModuleCreateInfo si{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
      si.codeSize = i ? sizeof invert16_spv : sizeof invert8_spv;
      si.pCode = i ? invert16_spv : invert8_spv;
      if (CreateShaderModule(d, &si, nullptr, &sm[i]) != VK_SUCCESS)
        return false;
      ci[i].sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
      ci[i].stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
      ci[i].stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
      ci[i].stage.module = sm[i];
      ci[i].stage.pName = i ? "invert16" : "invert8";
      ci[i].layout = layout;
    }
    const int rc = a->create_compute_pipelines(2, ci, pipes);
    for (VkShaderModule m : sm)
      DestroyShaderModule(d, m, nullptr);
    return rc == 0;
  }

  // a producer whose frame n is a picture made from the seed n
  struct Source
  {
    MvgpuFormat f;
    uint64_t id = 0;
    std::atomic<int> calls{ 0 };
    static int remake(void *user, int32_t n, void *env, MvgpuFrame *out)
    {
      Source &s = *(Source *)user;
      s.calls++;
      if (env != &s)
        return MVGPU_E_ARG;
      const Host h(s.f, 100 + n, 5);
      return a->upload(&s.f, h.rd, h.pitch, 0, s.id, n, out);
    }
  };
}

int main(int argc, char **argv)
{
  if (argc < 2)
  {
    std::printf("usage: vk_frames_test <library>\n");
    return 1;
  }
#ifdef _WIN32
  void *lib = (void *)LoadLibraryA(argv[1]);
#else
  void *lib = dlopen(argv[1], RTLD_NOW);
#endif
  check(lib != nullptr, "library loaded");
  if (!lib)
    return failed;
  // the helper must find the library that is loaded already
  std::string why;
  a = mvgpu::api(&why);
  check(a != nullptr, "helper: finds the loaded library and its interface");
  if (!a)
  {
    std::printf("%s\n", why.c_str());
    return failed;
  }
  const auto get = (MvgpuGetApiFn)mvgpu::detail::symbol(lib, MVGPU_GET_API_NAME);
  check(a->version == MVGPU_VERSION && a->size == sizeof(MvgpuApi), "version and size of the table");
  check(get(MVGPU_VERSION) == a && !get(MVGPU_VERSION + 1) && !get(MVGPU_VERSION - 1) && !get(MVGPU_MAKE_VERSION(1, 0)),
    "other versions are refused");

  dev.size = sizeof dev;
  const int di = a->device_info(&dev);
  check(di == 0 && dev.device && dev.features && dev.extension_count > 0 && dev.max_inputs >= 8, "device_info");
  if (di)
  {
    std::printf("no device: %s\n", a->reason());
    return failed;
  }
  std::printf("info: %s, queue family %u, %u extensions, up to %d inputs\n", dev.name, dev.queue_family, dev.extension_count,
    dev.max_inputs);
  check(!*a->reason(), "no reason with a device");
  {
    const auto *f2 = (const VkPhysicalDeviceFeatures2 *)dev.features;
    bool bda = false, s16 = false;
    int chain = 0;
    for (const VkBaseInStructure *p = (const VkBaseInStructure *)f2; p && chain < 9; p = p->pNext, chain++)
    {
      if (p->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES)
        bda = ((const VkPhysicalDeviceVulkan12Features *)p)->bufferDeviceAddress && ((const VkPhysicalDeviceVulkan12Features *)p)->storageBuffer8BitAccess;
      if (p->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES)
        s16 = ((const VkPhysicalDeviceVulkan11Features *)p)->storageBuffer16BitAccess;
    }
    check(chain == 4 && bda && s16 && f2->features.shaderInt16, "the promised features are reported");
    bool push = false;
    for (uint32_t i = 0; i < dev.extension_count; i++)
      push = push || !std::strcmp(dev.extensions[i], "VK_KHR_push_descriptor");
    check(push, "the promised extension is reported");
    uint8_t part[offsetof(MvgpuDevice, max_inputs) + 8];
    std::memset(part, 0xAB, sizeof part);
    const uint32_t small = offsetof(MvgpuDevice, max_inputs);
    std::memcpy(part, &small, 4);
    check(a->device_info((MvgpuDevice *)part) == 0 && part[small] == 0xAB, "a caller with a shorter struct is not written past its end");
  }
  check(make_pipelines(), "create_compute_pipelines");

  // formats
  MvgpuFormat f = format(640, 360, 8, 1, 1, 3), g = f;
  g.sample_type = MVGPU_SAMPLE_FLOAT; // 8 bit float
  const int YUV = MVGPU_COLOR_YUV, RGB = MVGPU_COLOR_RGB, INT = MVGPU_SAMPLE_UINT, FLT = MVGPU_SAMPLE_FLOAT;
  check(a->format_ok(&f) && !a->format_ok(&g) && !a->format_ok(nullptr), "format_ok");
  {
    MvgpuFormat no[] = { format(32, 32, 8, 0, 0, 1), format(64, 64, 33, 0, 0, 1), format(64, 64, 17, 0, 0, 1), format(640, 360, 8, 1, 1, 2),
      format(641, 360, 8, 1, 0, 3), format(640, 361, 8, 1, 1, 3), format(640, 360, 8, 3, 0, 3), other(format(640, 360, 8, 1, 1, 3), RGB, INT, 0),
      other(format(640, 360, 8, 0, 0, 1), RGB, INT, 0), other(format(641, 360, 8, 0, 0, 1), YUV, INT, MVGPU_PACKING_YUY2),
      other(format(640, 360, 8, 0, 0, 1), YUV, INT, MVGPU_PACKING_BGR), other(format(640, 360, 8, 0, 0, 3), RGB, INT, MVGPU_PACKING_BGR),
      other(format(640, 360, 24, 0, 0, 1), YUV, FLT, 0), format(640, 360, 8, 0, 0, 1) };
    no[13].reserved[1] = 1;
    bool ok = true;
    for (const MvgpuFormat &n : no)
      ok = ok && !a->format_ok(&n);
    check(ok, "impossible formats are refused");
  }

  // pictures through the GPU, plain and inverted, with the frame mark in between
  const MvgpuFormat all[] = { format(1920, 1080, 10, 1, 0, 3), format(722, 488, 8, 1, 1, 3), format(333, 77, 16, 0, 0, 3),
    format(641, 359, 8, 0, 0, 1), format(1001, 99, 12, 0, 0, 1),
    format(720, 480, 8, 2, 0, 3), format(720, 480, 8, 2, 2, 3), format(642, 480, 8, 1, 1, 4), format(642, 480, 10, 1, 0, 4),
    other(format(333, 77, 8, 0, 0, 3), RGB, INT, 0), other(format(333, 77, 12, 0, 0, 4), RGB, INT, 0),
    other(format(334, 77, 8, 0, 0, 1), YUV, INT, MVGPU_PACKING_YUY2), other(format(333, 77, 8, 0, 0, 1), RGB, INT, MVGPU_PACKING_BGR),
    other(format(333, 77, 8, 0, 0, 1), RGB, INT, MVGPU_PACKING_BGRA), other(format(333, 77, 16, 0, 0, 1), RGB, INT, MVGPU_PACKING_BGR),
    other(format(333, 77, 16, 0, 0, 1), RGB, INT, MVGPU_PACKING_BGRA), other(format(333, 77, 32, 0, 0, 1), YUV, FLT, 0),
    other(format(642, 480, 32, 1, 1, 3), YUV, FLT, 0), other(format(642, 480, 32, 1, 0, 4), YUV, FLT, 0),
    other(format(333, 77, 32, 0, 0, 3), RGB, FLT, 0), other(format(333, 77, 32, 0, 0, 4), RGB, FLT, 0),
    other(format(642, 480, 16, 1, 1, 3), YUV, FLT, 0), other(format(333, 77, 32, 0, 0, 1), YUV, INT, 0) };
  for (const MvgpuFormat &t : all)
  {
    char what[160];
    const Host src(t, 7, 9);
    Host dst(t, 1, 3), inv(t, 2, 0);
    MvgpuFrame in = {}, back = {}, out = {}, c = {};
    int r[8] = {};
    r[0] = a->upload(&t, src.rd, src.pitch, 0, 0, 0, &in);
    const bool can_invert = t.sample_type == INT && t.bytes <= 2; // the others: copied twice
    std::vector<uint8_t> row((size_t)t.width * t.bytes * samples(t), 0x55);
    r[1] = a->frame_read(row.data(), row.size(), &back); // a picture: 0
    r[2] = a->frame_write(row.data(), row.size(), &in);
    r[3] = a->frame_read(row.data(), row.size(), &back) - 1;
    const bool same = !std::memcmp(&in, &back, sizeof in) && !std::memcmp(&in.format, &t, sizeof t);
    r[4] = go(&back, 1, &t, rec_copy, nullptr, &c);
    r[5] = go(&c, 1, &t, can_invert ? rec_invert : rec_copy, nullptr, &out);
    r[6] = a->download(&c, &t, dst.wr, dst.pitch);
    r[7] = a->download(&out, &t, inv.wr, inv.pitch);
    bool ok = same;
    for (int x : r)
      ok = ok && x == 0;
    std::snprintf(what, sizeof what, "%dx%d %d bit%s%s sub %d,%d planes %d packing %d: mark, copy, invert (codes %d %d %d %d %d %d %d %d)", t.width,
      t.height, t.bits, t.sample_type == FLT ? " float" : "", t.color == RGB ? " RGB" : "", t.sub_x, t.sub_y, t.planes, t.packing, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
    check(ok && dst.is(src, false) && inv.is(src, can_invert), what);
  }

  const Host src(f, 3, 0);
  Host dst(f, 4, 0);
  MvgpuFrame in = {}, out = {};
  check(a->upload(&f, src.rd, src.pitch, 0, 0, 0, &in) == 0, "upload");
  // the most inputs
  {
    std::vector<MvgpuFrame> many(dev.max_inputs + 1, in);
    check(go(many.data(), dev.max_inputs, &f, rec_copy, nullptr, &out) == 0 && a->download(&out, &f, dst.wr, dst.pitch) == 0 &&
      dst.is(src, false), "max_inputs inputs");
    check(go(many.data(), dev.max_inputs + 1, &f, rec_copy, nullptr, &out) == MVGPU_E_ARG, "one more is refused");
  }
  // keyed uploads share one frame
  {
    int clip = 0;
    MvgpuFrame x = {}, y = {}, z = {};
    const uint64_t k = a->picture_key(&clip, 5);
    check(a->upload(&f, src.rd, src.pitch, k, 0, 0, &x) == 0 && a->upload(&f, src.rd, src.pitch, k, 0, 0, &y) == 0 && x.id == y.id &&
      a->upload(&f, src.rd, src.pitch, a->picture_key(&clip, 6), 0, 0, &z) == 0 && z.id != x.id, "keyed uploads are shared");
  }
  // errors
  {
    MvgpuFrame bad = in;
    bad.id = 0xFFFFFFFFFFull;
    check(go(&bad, 1, &f, rec_copy, nullptr, &out) == MVGPU_E_GONE && a->pin(&bad) == MVGPU_E_GONE &&
      a->download(&bad, &f, dst.wr, dst.pitch) == MVGPU_E_GONE, "an unknown frame is gone");
    check(a->remake(&in, nullptr, 0, &out) == MVGPU_E_PRODUCER, "remake without a producer");
    const MvgpuFormat smaller = format(640, 358, 8, 1, 1, 3);
    check(a->download(&in, &smaller, dst.wr, dst.pitch) == MVGPU_E_ARG, "download as another format");
    check(go(&in, 1, &f, [](void *, void *, int32_t, const MvgpuImage *const *, const MvgpuImage *) { return 42; }, nullptr, &out) == 42,
      "the record function's own code comes back");
    check(go(&in, 1, &f, [](void *, void *, int32_t, const MvgpuImage *const *, const MvgpuImage *) -> int { throw std::runtime_error("x"); },
      nullptr, &out) == MVGPU_E_DEVICE, "a record function that throws");
    int nested = 0;
    check(go(&in, 1, &f, [](void *u, void *cb, int32_t n, const MvgpuImage *const *i, const MvgpuImage *o) {
      MvgpuFrame x = {};
      *(int *)u = a->pin(&x);
      return rec_copy(nullptr, cb, n, i, o);
    }, &nested, &out) == 0 && nested == MVGPU_E_NESTED, "a call inside a record function is refused, not a deadlock");
    check(go(&in, 1, nullptr, [](void *, void *, int32_t, const MvgpuImage *const *, const MvgpuImage *o) { return o ? 1 : 0; }, nullptr,
      nullptr) == 0, "run without an output frame");
    check(go(&in, 1, &f, rec_copy, nullptr, &out) == 0 && a->download(&out, &f, dst.wr, dst.pitch) == 0 && dst.is(src, false),
      "the library works after all that");
    uint64_t row[16] = {};
    check(a->frame_write(row, sizeof row, &in) == 0, "mark");
    ((uint32_t *)row)[2]++; // another layout
    check(a->frame_read(row, sizeof row, &out) == MVGPU_E_UNKNOWN, "a mark of another library version is no picture");
  }
  // frames dropped from GPU memory (run with MVCUDA_CACHE_MB=1 or so: every frame is dropped at once) and made again,
  // by several threads
  {
    Source s{ format(1280, 720, 8, 1, 1, 3) };
    s.id = a->producer_create(Source::remake, &s, 7);
    check(s.id != 0, "producer_create");
    std::vector<MvgpuFrame> old(24);
    bool ok = true;
    for (int i = 0; i < 24; i++)
      ok = ok && Source::remake(&s, i, &s, &old[i]) == 0;
    s.calls = 0;
    std::atomic<bool> good{ ok };
    std::vector<std::thread> th;
    for (int t = 0; t < 4; t++)
      th.emplace_back([&, t] {
        for (int i = t; i < 24; i += 4)
        {
          const MvgpuFrame two[2] = { old[(i + 1) % 24], old[i] };
          MvgpuRun r = {};
          r.size = sizeof r;
          r.in = two;
          r.n_in = 2;
          r.out_format = &s.f;
          r.record = rec_copy; // copies the last input
          MvgpuFrame o = {};
          int rc = mvgpu::run(a, r, &o, [&](int, MvgpuFrame &x) { return a->remake(&x, &s, 7, &x); });
          if (rc == 0)
            rc = a->pin(&o);
          Host got(s.f, 1, 0);
          if (rc || a->download(&o, &s.f, got.wr, got.pitch) || !got.is(Host(s.f, 100 + i, 5), false))
            good = false;
          a->unpin(&o);
        }
      });
    for (auto &t : th)
      t.join();
    std::printf("info: %d frames made again\n", s.calls.load());
    check(good, "4 threads, 2 inputs each, dropped frames made again");
    const char *mb = std::getenv("MVCUDA_CACHE_MB");
    if (mb && std::atoi(mb) <= 8)
      check(s.calls > 0, "(small budget) frames were dropped");
    // another script environment: refused without a call of the producer; an unknown one on either side is not checked
    MvgpuFrame x = {};
    s.calls = 0;
    check(a->remake(&old[0], &s, 8, &x) == MVGPU_E_ENVIRONMENT && s.calls == 0, "remake from another environment");
    check(a->remake(&old[0], &s, 0, &x) == 0 && s.calls == 1, "remake from an unknown environment");
    // frames held with frame_ref stay readable from every thread, however many others are made
    MvgpuFrame held[6];
    ok = true;
    for (int i = 0; i < 6; i++)
      ok = ok && Source::remake(&s, i, &s, &held[i]) == 0 && a->frame_ref(&held[i]) == 0;
    ok = ok && a->frame_ref(&held[0]) == 0; // counted
    a->frame_unref(&held[0]);
    a->unpin(&held[1]); // no pin of ours: must not take the reference away
    ok = ok && a->pin(&held[2]) == 0;
    a->unpin(&held[2]);
    const auto readable = [&](int i) {
      Host got(s.f, 1, 0);
      return a->download(&held[i], &s.f, got.wr, got.pitch) == 0 && got.is(Host(s.f, 100 + i, 5), false);
    };
    for (int i = 6; i < 40; i++)
      ok = ok && Source::remake(&s, i, &s, &x) == 0;
    std::thread([&] {
      for (int i = 0; i < 6; i++)
        ok = readable(i) && ok;
    }).join();
    check(ok, "frame_ref keeps frames");
    for (int i = 0; i < 6; i++)
      a->frame_unref(&held[i]);
    a->frame_unref(&held[0]); // one too many: nothing happens
    for (int i = 6; i < 40; i++)
      ok = ok && Source::remake(&s, i, &s, &x) == 0;
    if (mb && std::atoi(mb) <= 8)
    {
      bool gone = true;
      std::thread([&] {
        for (int i = 0; i < 6; i++)
          gone = a->pin(&held[i]) == MVGPU_E_GONE && gone;
      }).join();
      check(ok && gone, "(small budget) frame_unref lets them go");
    }
    a->producer_destroy(s.id);
    check(a->remake(&old[0], &s, 7, &x) == MVGPU_E_PRODUCER, "remake after producer_destroy");
  }
  {
    const auto get_i = (PFN_vkGetInstanceProcAddr)dev.get_instance_proc_addr;
    const auto dp = (PFN_vkDestroyPipeline)get_i((VkInstance)dev.instance, "vkDestroyPipeline");
    const auto dl = (PFN_vkDestroyPipelineLayout)get_i((VkInstance)dev.instance, "vkDestroyPipelineLayout");
    for (uint64_t p : pipes)
      dp((VkDevice)dev.device, (VkPipeline)p, nullptr);
    dl((VkDevice)dev.device, layout, nullptr);
  }
  std::printf("%d failed\n", failed.load());
  return failed;
}
