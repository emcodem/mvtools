// GPU engine of the resampler: buffers, streams, uploads / downloads and the zero-copy path; the kernels are written in
// Slang (src/slang/conv.slang, launched by engine_slang.cu): the only FMAs are the explicit fma_rn per tap, in ascending
// tap order, exactly as std::fma in the CPU engine. Compiled with --fmad=false like the kernels.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "cuda/engine_cuda.h"
#include "cuda/engine_slang.h"

namespace cudaconvolution {
namespace {

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw CudaError(std::string("CUDA error in ") + what + ": " + cudaGetErrorString(e));
}

// the arithmetic parameters of the kernels
slang::Params make_params(const Preset& p, const std::optional<EightBit>& eight) {
  slang::Params q{};
  q.offset_f = static_cast<float>(p.offset);
  q.ilo = p.has_intermediate_clip ? static_cast<float>(p.intermediate_lo - p.offset) : -INFINITY;
  q.ihi = p.has_intermediate_clip ? static_cast<float>(p.intermediate_hi - p.offset) : INFINITY;
  q.offset = p.offset;
  q.olo = p.output_lo;
  q.ohi = p.output_hi;
  q.trunc_rule = p.arith == Arith::F32FmaTrunc;  // 1: trunc(o + 0.5) (measured reference), 0: floor(o + 0.5)
  q.mirror = p.border == Border::Mirror;         // 0: replicate, 1: mirror without edge repeat
  q.lo8 = eight ? eight->lo : 0;                 // 8-bit samples: output limits after rounding to 8 bit
  q.hi8 = eight ? eight->hi : 255;
  return q;
}

template <class T> std::size_t plane_samples(const BasicPlane<T>& pl) { return static_cast<std::size_t>(pl.width) * pl.height; }

}  // namespace

// Per concurrent call: stream + device buffers for both source frames, the intermediate of one plane and the output.
// Sample buffers are in bytes (the engine's sample type decides the element size).
struct CudaEngine::Context {
  cudaStream_t stream = nullptr;
  cudaEvent_t done[3] = {nullptr, nullptr, nullptr};  // per plane: download complete
  unsigned char* src[2] = {nullptr, nullptr};  // planes packed without padding
  float* inter = nullptr;
  unsigned char* dst = nullptr;
  std::size_t src_cap[2] = {0, 0}, inter_cap = 0, dst_cap = 0;  // in elements
  // pinned host staging: DMA from/to pinned memory is faster and truly asynchronous (PCIe bound, see bench_cuda.cu)
  unsigned char* host_src[2] = {nullptr, nullptr};
  unsigned char* host_dst = nullptr;
  std::size_t host_src_cap[2] = {0, 0}, host_dst_cap = 0;  // in bytes

  ~Context() {
    cudaFree(src[0]);
    cudaFree(src[1]);
    cudaFree(inter);
    cudaFree(dst);
    cudaFreeHost(host_src[0]);
    cudaFreeHost(host_src[1]);
    cudaFreeHost(host_dst);
    for (cudaEvent_t e : done)
      if (e) cudaEventDestroy(e);
    if (stream) cudaStreamDestroy(stream);
  }

  static void ensure_host(unsigned char*& ptr, std::size_t& cap, std::size_t need) {
    if (cap >= need) return;
    cudaFreeHost(ptr);
    ptr = nullptr;
    cap = 0;
    if (cudaError_t e = cudaHostAlloc(&ptr, need, cudaHostAllocDefault); e != cudaSuccess)
      throw CudaError(std::string("cannot allocate ") + std::to_string(need >> 20) + " MB of pinned host memory (" +
                      cudaGetErrorString(e) + "); fewer Prefetch threads or cpu=true");
    cap = need;
  }

  template <class T> static void ensure(T*& ptr, std::size_t& cap, std::size_t need, const char* what) {
    if (cap >= need) return;
    cudaFree(ptr);
    ptr = nullptr;
    cap = 0;
    if (cudaError_t e = cudaMalloc(&ptr, need * sizeof(T)); e != cudaSuccess)
      throw CudaError(std::string("cannot allocate ") + std::to_string(need * sizeof(T) >> 20) + " MB of GPU memory for " +
                      what + " (" + cudaGetErrorString(e) + "); fewer Prefetch threads or cpu=true");
    cap = need;
  }
};

CudaEngine::CudaEngine(int device, Preset p, std::optional<EightBit> eight_bit)
    : device_(device), p_(std::move(p)), eight_(eight_bit) {
  check(cudaSetDevice(device_), "cudaSetDevice");
  slang::Tables tb = slang::make_tables(p_);
  if (!tb.ti) throw CudaError("cannot upload the kernel tables");
  slang_ti_ = tb.ti;
  slang_tw_ = tb.tw;
  // load the kernels now: with lazy module loading the first launch would load them, possibly on another library's
  // stream-submitting thread (zero-copy path), where a module load can stall all its work
  check(slang::preload(eight_ ? 1 : 2), "loading the kernels");
}

CudaEngine::~CudaEngine() {
  cudaSetDevice(device_);
  idle_.clear();
  slang::Tables tb{slang_ti_, slang_tw_};
  slang::free_tables(tb);
}

std::size_t CudaEngine::bytes_per_context(const ConstFrame& src, const Frame& dst) {
  std::size_t s = 0, d = 0, inter = 0;
  for (int i = 0; i < 3; ++i) {
    s += plane_samples(src.plane[i]);
    d += plane_samples(dst.plane[i]);
    inter = std::max(inter, static_cast<std::size_t>(src.plane[i].height) * dst.plane[i].width);
  }
  return 2 * s * sizeof(uint16_t) + inter * sizeof(float) + d * sizeof(uint16_t);
}

std::unique_ptr<CudaEngine::Context> CudaEngine::acquire() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!idle_.empty()) {
      auto ctx = std::move(idle_.back());
      idle_.pop_back();
      return ctx;
    }
  }
  auto ctx = std::make_unique<Context>();
  check(cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking), "cudaStreamCreate");
  for (cudaEvent_t& e : ctx->done) check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "cudaEventCreate");
  return ctx;
}

void CudaEngine::release(std::unique_ptr<Context> ctx) {
  std::lock_guard<std::mutex> lock(mutex_);
  idle_.push_back(std::move(ctx));
}

template <class T> void CudaEngine::require_type() const {
  if ((sizeof(T) == 1) != eight_.has_value())
    throw std::logic_error(eight_ ? "CudaEngine: this engine works on 8-bit frames, got 16-bit frames"
                                  : "CudaEngine: this engine works on 16-bit frames, got 8-bit frames");
}

void CudaEngine::process_frame(const ConstFrame& first, const ConstFrame& second, const Frame& out) {
  process<uint16_t>(first, second, out);
}

void CudaEngine::process_frame(const ConstFrame8& first, const ConstFrame8& second, const Frame8& out) {
  process<uint8_t>(first, second, out);
}

template <class T>
void CudaEngine::process(const BasicFrame<const T>& first, const BasicFrame<const T>& second, const BasicFrame<T>& out) {
  require_type<T>();
  check(cudaSetDevice(device_), "cudaSetDevice");
  auto ctx = acquire();
  struct Releaser {
    CudaEngine* e;
    std::unique_ptr<Context>& c;
    ~Releaser() {
      if (c) e->release(std::move(c));
    }
  } releaser{this, ctx};

  std::size_t src_n = 0, dst_n = 0, inter_n = 0;
  for (int i = 0; i < 3; ++i) {
    const BasicPlane<const T>& s = first.plane[i];
    const BasicPlane<T>& d = out.plane[i];
    if (d.width * p_.factor_h != s.width || d.height * p_.factor_v != s.height)
      throw std::invalid_argument("CudaEngine: plane sizes do not match the factors");
    src_n += plane_samples(s);
    dst_n += plane_samples(d);
    inter_n = std::max(inter_n, static_cast<std::size_t>(s.height) * d.width);
  }
  for (int f = 0; f < (p_.interlaced ? 2 : 1); ++f) {
    Context::ensure(ctx->src[f], ctx->src_cap[f], src_n * sizeof(T), "the source frames");
    Context::ensure_host(ctx->host_src[f], ctx->host_src_cap[f], src_n * sizeof(T));
  }
  Context::ensure_host(ctx->host_dst, ctx->host_dst_cap, dst_n * sizeof(T));
  Context::ensure(ctx->inter, ctx->inter_cap, inter_n, "the intermediate");
  Context::ensure(ctx->dst, ctx->dst_cap, dst_n * sizeof(T), "the output frame");
  cudaStream_t st = ctx->stream;

  // Per plane: pack into pinned memory in chunks, each chunk's DMA overlaps packing the next one; the plane's kernels
  // run while the next plane is packed; its download is unpacked while later planes still compute.
  constexpr std::size_t kChunkBytes = std::size_t(4) << 20;
  constexpr int kBlock = 128;
  const slang::Params sp = make_params(p_, eight_);
  const slang::Tables tb{slang_ti_, slang_tw_};
  const BasicFrame<const T>* srcs[2] = {&first, &second};
  const int frames = p_.interlaced ? 2 : 1;
  T* const dst_dev = reinterpret_cast<T*>(ctx->dst);
  T* const dst_host = reinterpret_cast<T*>(ctx->host_dst);
  std::size_t src_off = 0, dst_off = 0;
  for (int i = 0; i < 3; ++i) {
    const BasicPlane<const T>& s0 = first.plane[i];
    const BasicPlane<T>& d = out.plane[i];
    for (int f = 0; f < frames; ++f) {
      const BasicPlane<const T>& s = srcs[f]->plane[i];
      T* h = reinterpret_cast<T*>(ctx->host_src[f]) + src_off;
      T* dev = reinterpret_cast<T*>(ctx->src[f]) + src_off;
      const int rows = std::max<int>(1, static_cast<int>(kChunkBytes / (s.width * sizeof(T))));
      for (int y0 = 0; y0 < s.height; y0 += rows) {
        const int y1 = std::min(s.height, y0 + rows);
        for (int y = y0; y < y1; ++y)
          std::memcpy(h + std::size_t(y) * s.width, s.data + y * s.stride, s.width * sizeof(T));
        const std::size_t off = std::size_t(y0) * s.width, n = std::size_t(y1 - y0) * s.width;
        check(cudaMemcpyAsync(dev + off, h + off, n * sizeof(T), cudaMemcpyHostToDevice, st), "upload");
      }
    }
    for (int f = 0; f < frames; ++f) {
      // interlaced: frame f feeds the rows of parity (first field parity) xor f
      const int row_first = p_.interlaced ? ((p_.tff ? 0 : 1) ^ f) : 0;
      const int row_step = p_.interlaced ? 2 : 1;
      const int nrows = (d.height - row_first + row_step - 1) / row_step;
      const dim3 grid_h((d.width + kBlock - 1) / kBlock, s0.height);
      const dim3 grid_v((d.width + kBlock - 1) / kBlock, nrows);
      slang::h_pass(sizeof(T), grid_h, st, ctx->src[f], static_cast<int>(src_off), s0.width, s0.height, ctx->inter,
                    d.width, p_.factor_h, tb, i == 0 ? 0 : 1, sp);
      slang::v_pass(sizeof(T), grid_v, st, ctx->inter, d.width, s0.height, ctx->dst, static_cast<int>(dst_off), row_first,
                    row_step, nrows, p_.factor_v, tb, sp);
    }
    check(cudaGetLastError(), "kernel launch");
    check(cudaMemcpyAsync(dst_host + dst_off, dst_dev + dst_off, plane_samples(d) * sizeof(T), cudaMemcpyDeviceToHost, st),
          "download");
    check(cudaEventRecord(ctx->done[i], st), "cudaEventRecord");
    src_off += plane_samples(s0);
    dst_off += plane_samples(d);
  }

  // unpack each plane into the (pitched) output frame as soon as its download is complete
  dst_off = 0;
  for (int i = 0; i < 3; ++i) {
    const BasicPlane<T>& d = out.plane[i];
    check(cudaEventSynchronize(ctx->done[i]), "kernel execution");
    const T* h = dst_host + dst_off;
    for (int y = 0; y < d.height; ++y, h += d.width) std::memcpy(d.data + y * d.stride, h, d.width * sizeof(T));
    dst_off += plane_samples(d);
  }
}

struct CudaEngine::DeviceJob {
  CudaEngine* engine;
  std::unique_ptr<Context> ctx;
  int dw[3], dh[3], sw[3], sh[3];  // output / source plane sizes
  bool host_output;
};

void CudaEngine::DeviceJobDeleter::operator()(DeviceJob* j) const {
  if (j->ctx) j->engine->release(std::move(j->ctx));
  delete j;
}

CudaEngine::DeviceJobPtr CudaEngine::prepare_device(const Frame& out_shape, bool host_output) {
  return prepare<uint16_t>(out_shape, host_output);
}

CudaEngine::DeviceJobPtr CudaEngine::prepare_device(const Frame8& out_shape, bool host_output) {
  return prepare<uint8_t>(out_shape, host_output);
}

template <class T> CudaEngine::DeviceJobPtr CudaEngine::prepare(const BasicFrame<T>& out_shape, bool host_output) {
  require_type<T>();
  check(cudaSetDevice(device_), "cudaSetDevice");
  DeviceJobPtr job(new DeviceJob{this, acquire(), {}, {}, {}, {}, host_output});
  std::size_t dst_n = 0, inter_n = 0;
  for (int i = 0; i < 3; ++i) {
    const BasicPlane<T>& d = out_shape.plane[i];
    job->dw[i] = d.width;
    job->dh[i] = d.height;
    job->sw[i] = d.width * p_.factor_h;
    job->sh[i] = d.height * p_.factor_v;
    dst_n += plane_samples(d);
    inter_n = std::max(inter_n, static_cast<std::size_t>(job->sh[i]) * d.width);
  }
  Context::ensure(job->ctx->inter, job->ctx->inter_cap, inter_n, "the intermediate");
  if (host_output) {
    Context::ensure(job->ctx->dst, job->ctx->dst_cap, dst_n * sizeof(T), "the output frame");
    Context::ensure_host(job->ctx->host_dst, job->ctx->host_dst_cap, dst_n * sizeof(T));
  }
  return job;
}

int CudaEngine::launch_device(DeviceJob& job, const DevicePlanes& first, const DevicePlanes& second,
                              void* const out_dev[3], void* stream) noexcept {
  // never switch the device here: the current context belongs to the calling library's thread
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev != device_) return -10;
  if (!out_dev && !job.host_output) return -11;
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  auto run = [&](auto sample) -> int {
    using T = decltype(sample);
    constexpr int kBlock = 128;
    const slang::Params sp = make_params(p_, eight_);
    const slang::Tables tb{slang_ti_, slang_tw_};
    const DevicePlanes* srcs[2] = {&first, &second};
    const int frames = p_.interlaced ? 2 : 1;
    std::size_t dst_off = 0;
    for (int i = 0; i < 3; ++i) {
      const int dw = job.dw[i], dh = job.dh[i], sw = job.sw[i], sh = job.sh[i];
      T* dst = out_dev ? static_cast<T*>(out_dev[i]) : reinterpret_cast<T*>(job.ctx->dst) + dst_off;
      for (int f = 0; f < frames; ++f) {
        const int row_first = p_.interlaced ? ((p_.tff ? 0 : 1) ^ f) : 0;
        const int row_step = p_.interlaced ? 2 : 1;
        const int nrows = (dh - row_first + row_step - 1) / row_step;
        const dim3 grid_h((dw + kBlock - 1) / kBlock, sh);
        const dim3 grid_v((dw + kBlock - 1) / kBlock, nrows);
        // zero-copy planes: each plane is its own buffer start (element offset 0)
        slang::h_pass(sizeof(T), grid_h, st, srcs[f]->plane[i], 0, sw, sh, job.ctx->inter, dw, p_.factor_h, tb,
                      i == 0 ? 0 : 1, sp);
        slang::v_pass(sizeof(T), grid_v, st, job.ctx->inter, dw, sh, dst, 0, row_first, row_step, nrows, p_.factor_v, tb, sp);
      }
      const std::size_t n = static_cast<std::size_t>(dw) * dh;
      if (!out_dev && cudaMemcpyAsync(reinterpret_cast<T*>(job.ctx->host_dst) + dst_off, dst, n * sizeof(T),
                                      cudaMemcpyDeviceToHost, st) != cudaSuccess)
        return -2;
      dst_off += n;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
  };
  return eight_ ? run(uint8_t{}) : run(uint16_t{});
}

void CudaEngine::finish_device(DeviceJob& job, const Frame& out) { finish<uint16_t>(job, out); }

void CudaEngine::finish_device(DeviceJob& job, const Frame8& out) { finish<uint8_t>(job, out); }

template <class T> void CudaEngine::finish(DeviceJob& job, const BasicFrame<T>& out) {
  require_type<T>();
  const T* h = reinterpret_cast<const T*>(job.ctx->host_dst);
  for (int i = 0; i < 3; ++i) {
    const BasicPlane<T>& d = out.plane[i];
    for (int y = 0; y < d.height; ++y, h += d.width) std::memcpy(d.data + y * d.stride, h, d.width * sizeof(T));
  }
}

}  // namespace cudaconvolution
