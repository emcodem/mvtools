// VapourSynth GPU frames (R82 and newer) <-> the token frames of the Cuda* filters, without a round trip through host
// memory. Included by bridge.cpp (inside its anonymous namespace) when the build has the Vulkan headers.
//
//   a GPU clip given to a Cuda* filter   every frame is copied on the GPU into a device frame, the filter reads tokens
//   CudaDownload(clip, vs_gpu=1)         every token's device frame is copied on the GPU into a VapourSynth GPU frame
//
// VapourSynth and the GPU library have a Vulkan device each. VapourSynth exports the memory of its planes, the library
// imports it (cached by memory id) and copies on its own queue; both sides wait on the host, so no frame is handed on
// with GPU work pending. Both need the same GPU: the library takes VapourSynth's (by UUID) when it has not chosen one.
//
// Whenever this route is not possible (older VapourSynth, another GPU, no memory export, a format the device frames do
// not have) the clip goes the normal way through host memory, with one message on stderr saying why.

struct GpuApi
{
  decltype(&mvcuda_api_version) version = nullptr;
  decltype(&mvcuda_ext_open) ext_open = nullptr;
  decltype(&mvcuda_ext_close) ext_close = nullptr;
  decltype(&mvcuda_ext_imported) ext_imported = nullptr;
  decltype(&mvcuda_frame_from_ext) from_ext = nullptr;
  decltype(&mvcuda_frame_to_ext) to_ext = nullptr;
  decltype(&mvcuda_frame_upload) upload = nullptr;
  decltype(&mvcuda_frame_stats) stats = nullptr;
  decltype(&mvcuda_producer_register) producer_register = nullptr;
  decltype(&mvcuda_producer_unregister) producer_unregister = nullptr;
  decltype(&mvcuda_token_regenerate) regenerate = nullptr;
  decltype(&mvcuda_token_pin) pin = nullptr;
  decltype(&mvcuda_token_unpin) unpin = nullptr;
  decltype(&mvcuda_token_hold) hold = nullptr;
  decltype(&mvcuda_device_select) device_select = nullptr;
  bool ok = false;
  std::string why;

  static const GpuApi &get()
  {
    static const GpuApi a;
    return a;
  }

private:
  template <class F> static bool load(void *lib, F &f, const char *name)
  {
    f = reinterpret_cast<F>(dynlib::symbol(lib, name));
    return f != nullptr;
  }
  GpuApi()
  {
    // the library the plugins of this folder use (loaded once per process, so the same frame registry)
    void *lib = dynlib::open_gpu(dynlib::module_dir(reinterpret_cast<const void *>(&debug_log)));
    if (!lib)
    {
      why = "the GPU library is not next to mvtools_vsbridge";
      return;
    }
    if (!load(lib, version, "mvcuda_api_version") || version() != MVCUDA_API_VERSION)
    {
      why = "the GPU library is of another release";
      return;
    }
    ok = load(lib, ext_open, "mvcuda_ext_open") && load(lib, ext_close, "mvcuda_ext_close") &&
         load(lib, ext_imported, "mvcuda_ext_imported") && load(lib, from_ext, "mvcuda_frame_from_ext") &&
         load(lib, to_ext, "mvcuda_frame_to_ext") && load(lib, upload, "mvcuda_frame_upload") &&
         load(lib, stats, "mvcuda_frame_stats") && load(lib, producer_register, "mvcuda_producer_register") &&
         load(lib, producer_unregister, "mvcuda_producer_unregister") &&
         load(lib, regenerate, "mvcuda_token_regenerate") && load(lib, pin, "mvcuda_token_pin") &&
         load(lib, unpin, "mvcuda_token_unpin") && load(lib, hold, "mvcuda_token_hold") &&
         load(lib, device_select, "mvcuda_device_select");
    if (!ok)
      why = "this GPU library cannot share frames (only mvtools_gpu can)";
  }
};

// What the filters of one VapourSynth core share: its exporter number (the core's memory ids are unique per core) and
// the declaration of the library's GPU memory to the core, so that its frame cache leaves room for it.
struct GpuCore
{
  const VSVULKANAPI *vk = nullptr;
  unsigned long long exporter = 0;

  explicit GpuCore(VSCore *c) : vk(g_vsapi->getVulkanAPI()), core(c)
  {
    static std::atomic<unsigned long long> next{0};
    exporter = ++next;
    char err[256] = {};
    resv = vk->reserveGPUMemory(core, 0, err, (int)sizeof(err)); // (null: the memory is just not declared)
  }
  ~GpuCore()
  {
    GpuApi::get().ext_close(exporter);
    if (resv)
      vk->releaseGPUMemoryReservation(resv);
  }
  // after a frame: declares the device frames and, where the system counts them a second time, the imports. With a small
  // limit (core.max_vram_cache_size) not all of them: the core can free only its own memory, and over its limit it runs
  // one frame at a time, so 3/4 of the limit, at most CORE_SHARE, is left to it.
  void account()
  {
    if (!resv)
      return;
    std::unique_lock<std::mutex> l(account_m, std::try_to_lock); // (updates of one reservation may not overlap)
    if (!l.owns_lock())
      return; // another thread is at it
    MvCudaFrameStats s;
    GpuApi::get().stats(&s);
    const long long total =
        (long long)s.bytes + (VS_GPU_IMPORT_CHARGED_AGAIN ? (long long)GpuApi::get().ext_imported() : 0);
    if (std::llabs(total - counted) < (32LL << 20))
      return;
    counted = total;
    VSVulkanCoreInfo ci;
    memset(&ci, 0, sizeof(ci));
    char err[256] = {};
    long long most = total;
    if (!vk->getVulkanCoreInfo(core, &ci, err, (int)sizeof(err)) && ci.limit > 0)
      most = ci.limit - std::min((long long)ci.limit / 4 * 3, CORE_SHARE);
    vk->updateGPUMemoryReservation(resv, std::min(total, most));
  }

  static std::shared_ptr<GpuCore> get(VSCore *core)
  {
    static std::mutex m;
    static std::map<VSCore *, std::weak_ptr<GpuCore>> cores;
    std::lock_guard<std::mutex> l(m);
    std::weak_ptr<GpuCore> &w = cores[core];
    std::shared_ptr<GpuCore> p = w.lock();
    if (!p)
      w = p = std::make_shared<GpuCore>(core);
    return p;
  }

private:
  static constexpr long long CORE_SHARE = 2048LL << 20;
  VSCore *core;
  VSGPUMemoryReservation *resv = nullptr;
  std::mutex account_m;
  long long counted = 0; // at the last declaration
};

// R82 or newer with the API this file was built for. R81 has the same API version, but its GPU frames end up in system
// memory with current NVIDIA drivers; the GPU table has no version of its own, so another API version is refused.
bool gpu_core_known(VSCore *core, std::string &why)
{
  VSCoreInfo ci;
  g_vsapi->getCoreInfo(core, &ci);
  if (ci.core < 82)
  {
    why = "VapourSynth R82 or newer is needed, this is R" + std::to_string(ci.core);
    return false;
  }
  const int api = g_vsapi->getAPIVersion();
  if (api != VAPOURSYNTH_API_VERSION)
  {
    why = "this VapourSynth has API " + std::to_string(api >> 16) + "." + std::to_string(api & 0xffff) +
          ", this build knows the GPU frames of API 4.3";
    return false;
  }
  return true;
}

// true: GPU frames of this core can be shared with the GPU library (which is on the same GPU then)
bool gpu_share_ready(VSCore *core, const char *who, std::string &why)
{
  if (!gpu_core_known(core, why))
    return false;
  const GpuApi &a = GpuApi::get();
  if (!a.ok)
  {
    why = a.why;
    return false;
  }
  VSVulkanCoreInfo vi;
  memset(&vi, 0, sizeof(vi));
  char err[512] = {};
  if (g_vsapi->getVulkanAPI()->getVulkanCoreInfo(core, &vi, err, (int)sizeof(err)))
  {
    why = std::string("VapourSynth has no Vulkan device: ") + err;
    return false;
  }
#ifdef _WIN32
  const int handle = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
#else
  const int handle = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
#endif
  if (vi.exportHandleType != handle)
  {
    why = std::string("VapourSynth cannot export the memory of ") + vi.deviceName;
    return false;
  }
  if (a.ext_open(vi.deviceUUID, vi.deviceName, who, err, (int)sizeof(err)))
  {
    why = err;
    return false;
  }
  return true;
}

void gpu_say_once(const std::string &msg)
{
  static std::mutex m;
  static std::set<std::string> said;
  std::lock_guard<std::mutex> l(m);
  if (said.insert(msg).second)
    fprintf(stderr, "mvtools_vsbridge: %s\n", msg.c_str());
}

// the device frame format of a clip; false when device frames do not have it
bool gpu_format(const VSVideoInfo &vi, MvCudaFrameFormat &f)
{
  memset(&f, 0, sizeof(f));
  const VSVideoFormat &v = vi.format;
  if ((v.colorFamily != cfGray && v.colorFamily != cfYUV) || v.sampleType != stInteger || v.bitsPerSample < 8 ||
      v.bitsPerSample > 16 || v.subSamplingW > 1 || v.subSamplingH > v.subSamplingW || // (AviSynth has no 4:4:0)
      (size_t)vi.width * v.bytesPerSample < sizeof(MvCudaTokenHeader))
    return false;
  f.width = vi.width;
  f.height = vi.height;
  f.planes = v.numPlanes;
  f.bytes_per_sample = v.bytesPerSample;
  f.bits_per_sample = v.bitsPerSample;
  f.x_ratio_uv = 1 << v.subSamplingW;
  f.y_ratio_uv = 1 << v.subSamplingH;
  return true;
}

// exports every plane of a GPU frame; the handles belong to the caller, who gives them to the library (which takes them
// in every case)
bool gpu_export_planes(const GpuCore &gc, const VSFrame *f, int planes, MvCudaExtPlane out[3], std::string &why)
{
  char err[512] = {};
  memset(out, 0, sizeof(MvCudaExtPlane) * 3);
  for (int p = 0; p < planes; ++p)
  {
    VSVulkanExportedMemory e;
    memset(&e, 0, sizeof(e));
    if (gc.vk->exportGPUPlane(f, p, &e, err, (int)sizeof(err)))
    {
      why = std::string("exportGPUPlane: ") + err;
      for (int q = 0; q < p; ++q) // not given to the library
#ifdef _WIN32
        CloseHandle((HANDLE)(uintptr_t)out[q].handle);
#else
        close((int)out[q].handle);
#endif
      return false;
    }
    out[p].handle = (unsigned long long)e.handle;
    out[p].exporter = gc.exporter;
    out[p].memory_id = e.memoryId;
    out[p].memory_size = e.memorySize;
    out[p].memory_type = e.memoryTypeIndex;
    out[p].offset = e.offset;
    out[p].size = e.size;
    out[p].pitch = (long long)g_vsapi->getStride(f, p);
  }
  return true;
}

struct GpuNode
{
  std::string name; // for error messages
  VSNode *in = nullptr;
  VSNode *self = nullptr;
  VSVideoInfo vi;
  MvCudaFrameFormat fmt;
  std::shared_ptr<GpuCore> gc;
  VSCore *core = nullptr;
  // GPU clip -> tokens
  unsigned long long producer = 0; // registered by the clip's node, also used by its gate
  bool is_gate = false;
  std::mutex gate_m;
  VSNode *gate = nullptr;

  ~GpuNode()
  {
    if (producer && !is_gate)
      GpuApi::get().producer_unregister(producer); // no regeneration runs after this
    if (gate)
      g_vsapi->freeNode(gate);
    if (in)
      g_vsapi->freeNode(in);
  }
};

void VS_CC gpu_node_free(void *instance, VSCore *, const VSAPI *)
{
  GpuNode *d = static_cast<GpuNode *>(instance);
  if (d->self)
  {
    std::lock_guard<std::mutex> l(g_registry_mutex);
    g_registry.erase(d->self);
  }
  delete d;
}

const VSFrame *VS_CC gpu_upload_frame(int n, int ar, void *instance, void **, VSFrameContext *ctx, VSCore *core,
                                      const VSAPI *vsapi)
{
  GpuNode &d = *static_cast<GpuNode *>(instance);
  if (ar == arInitial)
  {
    vsapi->requestFrameFilter(n, d.in, ctx);
    return nullptr;
  }
  if (ar != arAllFramesReady)
    return nullptr;
  char err[512] = {};
  const VSFrame *src = d.gc->vk->getExportableFrameFilter(n, d.in, ctx, err, (int)sizeof(err));
  std::string why = err;
  VSFrame *dst = nullptr;
  MvCudaTokenHeader h;
  bool ok = src != nullptr;
  if (ok && d.gc->vk->waitGPUFrame(src, err, (int)sizeof(err)))
  {
    ok = false;
    why = std::string("waitGPUFrame: ") + err;
  }
  MvCudaExtPlane planes[3];
  if (ok && (ok = gpu_export_planes(*d.gc, src, d.fmt.planes, planes, why)))
  {
    const int rc = GpuApi::get().from_ext(&d.fmt, planes, d.producer, n, &h); // the copy has finished when it returns
    if (rc)
    {
      ok = false;
      why = "the frame could not be copied on the GPU (code " + std::to_string(rc) + ")";
    }
  }
  if (ok && d.is_gate && GpuApi::get().pin(h.token)) // until gpu_upload_regen has it in its thread
  {
    ok = false;
    why = "the frame was evicted at once";
  }
  if (ok)
  {
    dst = vsapi->newVideoFrame(&d.vi.format, d.vi.width, d.vi.height, src, core);
    memcpy(vsapi->getWritePtr(dst, 0), &h, sizeof(h)); // a token frame: only the header means something
  }
  if (src)
    vsapi->freeFrame(src);
  if (!ok)
  {
    vsapi->setFilterError((d.name + ": frame " + std::to_string(n) + ": " + why).c_str(), ctx);
    return nullptr;
  }
  d.gc->account();
  return dst;
}

// gpu_upload_regen inside a filter call that can be repeated: the GPU frame is an input of that call then, requested like
// any other missing frame, and copied here, in the thread that needs it.
int gpu_upload_again(GpuNode &d, int frame, CallCtx &c, MvCudaTokenHeader *out)
{
  if (!c.missing.empty())
    return -2; // given up already
  char err[512] = {};
  const VSFrame *src = d.gc->vk->getExportableFrameFilter(frame, d.in, c.ctx, err, (int)sizeof(err));
  if (!src)
  {
    c.missing.emplace_back(d.in, frame);
    return -2;
  }
  c.taken.emplace_back(d.in, frame);
  MvCudaExtPlane planes[3];
  std::string why;
  int rc = -2;
  if (d.gc->vk->waitGPUFrame(src, err, (int)sizeof(err)))
    why = std::string("waitGPUFrame: ") + err;
  else if (gpu_export_planes(*d.gc, src, d.fmt.planes, planes, why))
    rc = GpuApi::get().from_ext(&d.fmt, planes, d.producer, frame, out); // the copy has finished when it returns
  g_vsapi->freeFrame(src);
  if (rc)
    fprintf(stderr, "mvtools_vsbridge: %s: frame %d could not be made again: %s (code %d)\n", d.name.c_str(), frame,
            why.c_str(), rc);
  return rc;
}

// A consumer found the device frame of a token evicted. VapourSynth exports input frames only to a filter that
// requested them. A filter call that can be repeated requests it itself; for all others a second, uncached node on the
// same input (the gate, made at the first such regeneration: an earlier second consumer would cost a copy of every frame)
// makes the frame again.
int gpu_upload_regen(void *user, int frame, void *, MvCudaTokenHeader *out)
{
  GpuNode &d = *static_cast<GpuNode *>(user);
  if (t_call && t_call->can_repeat)
    return gpu_upload_again(d, frame, *t_call, out);
  {
    std::lock_guard<std::mutex> l(d.gate_m);
    if (!d.gate)
    {
      std::unique_ptr<GpuNode> g(new GpuNode);
      g->name = d.name;
      g->in = g_vsapi->addNodeRef(d.in);
      g->vi = d.vi;
      g->fmt = d.fmt;
      g->gc = d.gc;
      g->core = d.core;
      g->producer = d.producer;
      g->is_gate = true;
      const VSFilterDependency dep = {d.in, rpStrictSpatial};
      VSNode *node = g_vsapi->createVideoFilter2("CudaUploadAgain", &g->vi, gpu_upload_frame, gpu_node_free, fmParallel,
                                                 &dep, 1, g.get(), d.core);
      if (!node)
        return -2;
      g.release();
      g_vsapi->setCacheMode(node, cmForceDisable); // its tokens are used once
      d.gate = node;
    }
  }
  char err[512] = {};
  const VSFrame *f = g_vsapi->getFrame(frame, d.gate, err, (int)sizeof(err));
  if (!f)
  {
    fprintf(stderr, "mvtools_vsbridge: %s: frame %d could not be made again: %s\n", d.name.c_str(), frame, err);
    return -2;
  }
  memcpy(out, g_vsapi->getReadPtr(f, 0), sizeof(*out));
  g_vsapi->freeFrame(f);
  const int rc = GpuApi::get().hold(out->token); // reachable for this thread, as after its own upload
  GpuApi::get().unpin(out->token);
  return rc;
}

const VSFrame *VS_CC gpu_download_frame(int n, int ar, void *instance, void **frame_data, VSFrameContext *ctx,
                                        VSCore *core, const VSAPI *vsapi)
{
  GpuNode &d = *static_cast<GpuNode *>(instance);
  if (ar == arInitial)
  {
    vsapi->requestFrameFilter(n, d.in, ctx);
    return nullptr;
  }
  if (ar != arAllFramesReady)
    return nullptr;
  const GpuApi &a = GpuApi::get();
  const VSFrame *src = vsapi->getFrameFilter(n, d.in, ctx);
  MvCudaTokenHeader h;
  memcpy(&h, vsapi->getReadPtr(src, 0), sizeof(h));
  int rc = 0;
  std::string why;
  if (h.magic != MVCUDA_TOKEN_MAGIC || h.layout != MVCUDA_TOKEN_LAYOUT)
  {
    // a normal frame: to the device first
    const void *pl[3] = {};
    int pitch[3] = {};
    for (int p = 0; p < d.fmt.planes; ++p)
    {
      pl[p] = vsapi->getReadPtr(src, p);
      pitch[p] = (int)vsapi->getStride(src, p);
    }
    rc = a.upload(&d.fmt, pl, pitch, 0, 0, &h);
  }
  VSFrame *dst = rc ? nullptr : d.gc->vk->newGPUVideoFrame(&d.vi.format, d.vi.width, d.vi.height, src, core);
  if (!rc && !dst)
    why = "VapourSynth could not make a GPU frame";
  for (int attempt = 0; dst && attempt < 2; ++attempt)
  {
    MvCudaExtPlane planes[3];
    if (!gpu_export_planes(*d.gc, dst, d.fmt.planes, planes, why))
      break;
    rc = a.to_ext(h.token, &d.fmt, planes); // the copy has finished when it returns
    if (rc != MVCUDA_TOKEN_GONE || !h.producer || attempt)
      break;
    // evicted from the device frame registry: the producing filter makes it again (no filter in the call context, so
    // nothing is learned from its fetches)
    CallCtx call{nullptr, ctx, n, core};
    call.can_repeat = may_repeat(frame_data);
    CallCtx *prev = t_call;
    t_call = &call;
    MvCudaTokenHeader h2;
    const int rr = a.regenerate(h.producer, h.frame, &g_env, &h2);
    t_call = prev;
    if (repeat_call(call, frame_data))
    {
      vsapi->freeFrame(dst);
      vsapi->freeFrame(src);
      return nullptr;
    }
    if (rr)
    {
      rc = rr;
      break;
    }
    h = h2;
  }
  vsapi->freeFrame(src);
  if (rc || !why.empty() || !dst)
  {
    if (dst)
      vsapi->freeFrame(dst);
    if (why.empty())
      why = "the frame could not be copied on the GPU (code " + std::to_string(rc) + ")";
    vsapi->setFilterError((d.name + ": frame " + std::to_string(n) + ": " + why).c_str(), ctx);
    return nullptr;
  }
  d.gc->account();
  return dst;
}

// The node of either direction on `node`, which it takes over; nullptr with the reason in why (`node` stays the caller's)
// when the pictures cannot be shared.
VSNode *gpu_make_node(bool upload, VSNode *node, VSCore *core, std::string &why)
{
  std::unique_ptr<GpuNode> d(new GpuNode);
  d->name = upload ? "CudaUpload" : "CudaDownload";
  d->vi = *g_vsapi->getVideoInfo(node);
  d->core = core;
  if (!gpu_format(d->vi, d->fmt))
  {
    why = "only Gray / YUV 8 to 16 bit integer, 4:2:0 / 4:2:2 / 4:4:4, at least 68 bytes wide";
    return nullptr;
  }
  if (!gpu_share_ready(core, d->name.c_str(), why))
    return nullptr;
  VideoInfo avs;
  if (!registry_get(node, avs))
  {
    if (!avs_video_info(d->vi, avs, why))
      return nullptr;
    set_field_order(node, avs);
  }
  d->gc = GpuCore::get(core);
  if (upload)
    d->producer = GpuApi::get().producer_register(gpu_upload_regen, d.get());
  const VSFilterDependency dep = {node, rpStrictSpatial};
  VSNode *r = g_vsapi->createVideoFilterEx2(d->name.c_str(), &d->vi, upload ? gpu_upload_frame : gpu_download_frame,
                                            gpu_node_free, fmParallel, upload ? 0 : ffGPUOutput, &dep, 1, d.get(), core);
  if (!r)
  {
    why = "VapourSynth refused the clip";
    return nullptr;
  }
  d->in = node;
  d->self = r;
  if (upload)
  {
    // enough tokens for the filters that read a frame at about the same time; VapourSynth's own choice keeps hundreds,
    // whose device frames are evicted long before a later reader asks for them and must then be made again one by one
    g_vsapi->setCacheMode(r, cmForceEnable);
    g_vsapi->setCacheOptions(r, 1, 32, 0);
  }
  d.release(); // owned by VS now (gpu_node_free)
  std::lock_guard<std::mutex> l(g_registry_mutex);
  g_registry[r] = avs;
  return r;
}

// (the residency calls exist from API 4.3 on; an older VapourSynth has no GPU clips)
bool gpu_is_gpu_clip(VSNode *node)
{
  return g_vsapi->getAPIVersion() >= VAPOURSYNTH_API_VERSION && g_vsapi->getNodeResidency(node) == nrGPU;
}

// VapourSynth's own download of a GPU clip (takes over `node`); nullptr: err says why
VSNode *gpu_to_host(VSNode *node, std::string &err)
{
  VSMap *m = g_vsapi->createMap();
  g_vsapi->mapConsumeNode(m, "clip", node, maReplace);
  return vs_call("com.vapoursynth.std", "GPUDownload", m, err);
}

// A clip argument as a filter reads it (takes over `node`): a GPU clip becomes a token clip, or, when its pictures cannot
// be shared, a normal clip; any other clip stays as it is. All filters on one GPU clip share the node (one copy per frame).
// nullptr: err says why.
VSNode *gpu_clip_arg(VSNode *node, VSCore *core, std::string &err)
{
  if (!gpu_is_gpu_clip(node))
    return node;
  if (VSNode *r = find_gpu_reader(node))
  {
    g_vsapi->freeNode(node); // r holds a reference to it
    return r;
  }
  std::string why;
  if (VSNode *r = gpu_make_node(true, node, core, why))
    return r;
  gpu_say_once("a GPU clip goes through host memory: " + why);
  return gpu_to_host(node, err);
}

// What CudaDownload does not leave to the plugin: a GPU clip as input or output. true: done (out holds the clip or an error)
bool gpu_download(const VSMap *in, VSMap *out, VSCore *core)
{
  int e = 0;
  const bool vs_gpu = g_vsapi->mapGetInt(in, "vs_gpu", 0, &e) != 0; // (0 when not given)
  VSNode *node = g_vsapi->mapGetNode(in, "clip", 0, nullptr), *r = node;
  std::string why;
  if (gpu_is_gpu_clip(node))
  {
    if (!vs_gpu && !(r = gpu_to_host(node, why)))
    {
      g_vsapi->mapSetError(out, ("CudaDownload: " + why).c_str());
      return true;
    }
  }
  else if (!vs_gpu || !(r = gpu_make_node(false, node, core, why)))
  {
    if (vs_gpu)
      gpu_say_once("CudaDownload: vs_gpu gives a CPU clip: " + why);
    g_vsapi->freeNode(node);
    return false;
  }
  g_vsapi->mapConsumeNode(out, "clip", r, maAppend);
  return true;
}

// The first Cuda* filter of a process under VapourSynth R82 or newer: the library's automatic choice follows
// VapourSynth's rule (discrete first, then the most memory), so both take the same GPU without being told to.
void gpu_follow_vs_rule(const std::string &fname, VSCore *core)
{
  if (fname.compare(0, 4, "cuda") != 0)
    return;
  static std::once_flag once;
  std::call_once(once, [core] {
    std::string why;
    if (!gpu_core_known(core, why) || !GpuApi::get().ok)
      return;
    char err[512];
    GpuApi::get().device_select(nullptr, MVCUDA_DEVSEL_LARGEST, "VapourSynth", err, (int)sizeof(err));
  });
}
