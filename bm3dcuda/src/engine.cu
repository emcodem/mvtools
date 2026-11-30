// CudaBM3D device side (engine.h). Compiled with --fmad=false: every rounding step below is written out (_rn
// intrinsics) to equal AviSynth+ ConvertBits and the upstream VAggregate.
#include "engine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "bm3d_kernel.h"

namespace bm3dcuda {

namespace {

// AviSynth+ ConvertBits 8..16 bit -> float (convert_uintN_to_float_c): (v - src_offset_i) * mul + dst_offset
template <class T>
__global__ void k_to_float(const T* __restrict__ src, int src_pitch, float* __restrict__ dst, int stride, int w, int h,
                           int off_i, float mul, float doff) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
  if (x >= w || y >= h) return;
  const T v = reinterpret_cast<const T*>(reinterpret_cast<const char*>(src) + static_cast<size_t>(y) * src_pitch)[x];
  dst[static_cast<size_t>(y) * stride + x] = __fadd_rn(__fmul_rn(__int2float_rn(static_cast<int>(v) - off_i), mul), doff);
}

// accumulator += estimate (the upstream VAggregate sums the centres' slices in order into a zeroed buffer)
__global__ void k_add(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __fadd_rn(dst[i], src[i]);
}

// value = estimate / weight (VAggregate), then AviSynth+ ConvertBits float -> 8..16 bit as its AVX2 path does it:
// (v - src_offset) [luma limited only], fma with mul and dst_offset + 0.5, clamp in float, truncate
template <class T>
__global__ void k_from_float(const float* __restrict__ acc, int stride, int h_plane, T* __restrict__ out, int out_pitch,
                             int w, int h, bool sub, float soff, float mul, float doff_round, float maxv) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
  if (x >= w || y >= h) return;
  const size_t i = static_cast<size_t>(y) * stride + x;
  float v = __fdiv_rn(acc[i], acc[i + static_cast<size_t>(h_plane) * stride]);
  if (sub) v = __fsub_rn(v, soff);
  v = __fmaf_rn(v, mul, doff_round);
  v = fmaxf(fminf(v, maxv), 0.0f);  // NaN -> maxv, as _mm256_min_ps(v, max)
  reinterpret_cast<T*>(reinterpret_cast<char*>(out) + static_cast<size_t>(y) * out_pitch)[x] =
      static_cast<T>(__float2int_rz(v));
}

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

// AviSynth+ get_bits_conv_constants (convert_helper.h), the same float operations
static void conv_constants(bool chroma, bool fulls, bool fulld, int sb, int db, int& src_offset_i, float& src_offset,
                           float& mul, float& dst_offset) {
  src_offset = 0.0f;
  mul = 1.0f;
  dst_offset = 0.0f;
  float src_span = 1.0f, dst_span = 1.0f;
  if (sb != db || fulls != fulld) {
    if (chroma) {
      src_offset = (sb == 32) ? 0.0f : static_cast<float>(1 << (sb - 1));
      dst_offset = (db == 32) ? 0.0f : static_cast<float>(1 << (db - 1));
      src_span = (sb == 32) ? (fulls ? 0.5f : 112 / 255.0f)
                            : (fulls ? static_cast<float>((1 << sb) - 1) / 2.0f : static_cast<float>(112 << (sb - 8)));
      dst_span = (db == 32) ? (fulld ? 0.5f : 112 / 255.0f)
                            : (fulld ? static_cast<float>((1 << db) - 1) / 2.0f : static_cast<float>(112 << (db - 8)));
    } else {
      src_offset = (sb == 32) ? (fulls ? 0 : 16.0f / 255) : static_cast<float>(fulls ? 0 : (16 << (sb - 8)));
      dst_offset = (db == 32) ? (fulld ? 0 : 16.0f / 255) : static_cast<float>(fulld ? 0 : (16 << (db - 8)));
      src_span = (sb == 32) ? (fulls ? 1.0f : 219 / 255.0f)
                            : static_cast<float>(fulls ? ((1 << sb) - 1) : (219 << (sb - 8)));
      dst_span = (db == 32) ? (fulld ? 1.0f : 219 / 255.0f)
                            : static_cast<float>(fulld ? ((1 << db) - 1) : (219 << (db - 8)));
    }
  }
  mul = dst_span / src_span;
  src_offset_i = static_cast<int>(src_offset);
}

Engine::Engine(const Params& p, const Format& f, int device) : p_(p), f_(f), device_(device) {
  check(cudaSetDevice(device_), "cudaSetDevice");
  const int win = window();
  stride_ = (f_.width + 63) / 64 * 64;
  size_t off = 0;
  for (int q = 0; q < 3; ++q) {
    plane_off_[q] = off;
    if (q < f_.planes) off += static_cast<size_t>(plane_h(q)) * stride_;
  }
  frame_floats_ = off;

  // gather buffer and estimates
  size_t win_floats = 0, res_floats = 0, acc_floats = 0;
  const size_t refs = p_.final_ ? 2 : 1;
  if (p_.chroma) {
    const size_t n = static_cast<size_t>(f_.height) * stride_;
    win_floats = refs * 3 * win * n;
    for (int q = 0; q < 3; ++q) {
      res_off_[q] = static_cast<size_t>(q) * win * 2 * n;
      acc_off_[q] = static_cast<size_t>(q) * 2 * n;
    }
    res_floats = 3 * static_cast<size_t>(win) * 2 * n;
    acc_floats = 3 * 2 * n;
  } else {
    for (int q = 0; q < 3; ++q) {
      res_off_[q] = res_floats;
      acc_off_[q] = acc_floats;
      if (q < f_.planes && processed(q)) {
        const size_t n = static_cast<size_t>(plane_h(q)) * stride_;
        win_floats = std::max(win_floats, refs * win * n);
        res_floats += static_cast<size_t>(win) * 2 * n;
        acc_floats += 2 * n;
      }
    }
  }
  acc_floats_ = acc_floats;

  for (int q = 0; q < 3; ++q) {
    // upstream: assumes grayscale input, hard threshold 2.7
    sigma_k_[q] = p_.sigma[q] * ((3.0f / 4.0f) / 255.0f * 64.0f * (p_.final_ ? 1.0f : 2.7f));
    const bool chroma_plane = q > 0;
    conv_constants(chroma_plane, f_.full_range, f_.full_range, f_.bits, 32, to_f_[q].src_offset_i, to_f_[q].src_offset,
                   to_f_[q].mul, to_f_[q].dst_offset);
    conv_constants(chroma_plane, f_.full_range, f_.full_range, 32, f_.bits, from_f_[q].src_offset_i,
                   from_f_[q].src_offset, from_f_[q].mul, from_f_[q].dst_offset);
  }
  extractor_ = p_.extractor_exp ? std::ldexp(1.0f, p_.extractor_exp) : 0.0f;

  const size_t ring_floats = refs * win * frame_floats_;
  const size_t acc_total = static_cast<size_t>(win) * acc_floats_;
  check(cudaMalloc(&ring_, ring_floats * sizeof(float)), "cudaMalloc (frames)");
  check(cudaMalloc(&win_, std::max<size_t>(win_floats, 1) * sizeof(float)), "cudaMalloc (window)");
  check(cudaMalloc(&res_, std::max<size_t>(res_floats, 1) * sizeof(float)), "cudaMalloc (estimates)");
  check(cudaMalloc(&acc_, std::max<size_t>(acc_total, 1) * sizeof(float)), "cudaMalloc (accumulators)");
  bytes_ = (ring_floats + win_floats + res_floats + acc_total) * sizeof(float);
}

Engine::~Engine() {
  cudaSetDevice(device_);
  cudaFree(ring_);
  cudaFree(win_);
  cudaFree(res_);
  cudaFree(acc_);
}

int Engine::convert(void* stream, bool ref, int slot, const void* const planes[3], const int pitch[3]) {
  if (cudaSetDevice(device_) != cudaSuccess) return -2;
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  float* dst = ring_ + (static_cast<size_t>(ref ? window() : 0) + slot) * frame_floats_;
  for (int q = 0; q < f_.planes; ++q) {
    if (!p_.chroma && !processed(q)) continue;
    const int w = plane_w(q), h = plane_h(q);
    const dim3 grid((w + 127) / 128, h);
    const Conv& c = to_f_[q];
    if (f_.bytes == 1)
      k_to_float<uint8_t><<<grid, 128, 0, st>>>(static_cast<const uint8_t*>(planes[q]), pitch[q], dst + plane_off_[q],
                                                 stride_, w, h, c.src_offset_i, c.mul, c.dst_offset);
    else
      k_to_float<uint16_t><<<grid, 128, 0, st>>>(static_cast<const uint16_t*>(planes[q]), pitch[q],
                                                  dst + plane_off_[q], stride_, w, h, c.src_offset_i, c.mul,
                                                  c.dst_offset);
  }
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int Engine::centre(void* stream, const int* slots) {
  if (cudaSetDevice(device_) != cudaSuccess) return -2;
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  const int win = window();
  const int refs = p_.final_ ? 2 : 1;
  auto frame = [&](int o, int z) { return ring_ + (static_cast<size_t>(o) * win + slots[z]) * frame_floats_; };
  if (p_.chroma) {
    const size_t n = static_cast<size_t>(f_.height) * stride_;
    for (int o = 0; o < refs; ++o)
      for (int q = 0; q < 3; ++q)
        for (int z = 0; z < win; ++z)
          if (cudaMemcpyAsync(win_ + ((static_cast<size_t>(o) * 3 + q) * win + z) * n, frame(o, z) + plane_off_[q],
                              n * sizeof(float), cudaMemcpyDeviceToDevice, st) != cudaSuccess)
            return -2;
    if (cudaMemsetAsync(res_, 0, 3 * static_cast<size_t>(win) * 2 * n * sizeof(float), st) != cudaSuccess) return -2;
    return bm3d_launch(st, res_, win_, f_.width, f_.height, stride_, sigma_k_[0], p_.block_step[0], p_.bm_range[0],
                       p_.radius, p_.ps_num[0], p_.ps_range[0], true, sigma_k_[1], sigma_k_[2], p_.final_, extractor_);
  }
  for (int q = 0; q < f_.planes; ++q) {
    if (!processed(q)) continue;
    const size_t n = static_cast<size_t>(plane_h(q)) * stride_;
    for (int o = 0; o < refs; ++o)
      for (int z = 0; z < win; ++z)
        if (cudaMemcpyAsync(win_ + (static_cast<size_t>(o) * win + z) * n, frame(o, z) + plane_off_[q],
                            n * sizeof(float), cudaMemcpyDeviceToDevice, st) != cudaSuccess)
          return -2;
    float* res = res_ + res_off_[q];
    if (cudaMemsetAsync(res, 0, static_cast<size_t>(win) * 2 * n * sizeof(float), st) != cudaSuccess) return -2;
    const int rc = bm3d_launch(st, res, win_, plane_w(q), plane_h(q), stride_, sigma_k_[q], p_.block_step[q],
                               p_.bm_range[q], p_.radius, p_.ps_num[q], p_.ps_range[q], false, 0.0f, 0.0f, p_.final_,
                               extractor_);
    if (rc) return rc;
  }
  return 0;
}

int Engine::clear(void* stream, int acc) {
  if (cudaSetDevice(device_) != cudaSuccess) return -2;
  return cudaMemsetAsync(acc_ + static_cast<size_t>(acc) * acc_floats_, 0, acc_floats_ * sizeof(float),
                         static_cast<cudaStream_t>(stream)) == cudaSuccess
             ? 0
             : -2;
}

int Engine::add(void* stream, int acc, int z) {
  if (cudaSetDevice(device_) != cudaSuccess) return -2;
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  const int win = window();
  for (int q = 0; q < f_.planes; ++q) {
    if (!processed(q)) continue;
    const size_t n2 = 2 * static_cast<size_t>(p_.chroma ? f_.height : plane_h(q)) * stride_;
    float* dst = acc_ + static_cast<size_t>(acc) * acc_floats_ + acc_off_[q];
    const float* src = res_ + res_off_[q] + static_cast<size_t>(z) * n2;
    k_add<<<static_cast<unsigned>((n2 + 255) / 256), 256, 0, st>>>(dst, src, n2);
  }
  (void)win;
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int Engine::emit(void* stream, int acc, const void* const src[3], const int src_pitch[3], void* const out[3],
                 const int out_pitch[3]) {
  if (cudaSetDevice(device_) != cudaSuccess) return -2;
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  for (int q = 0; q < f_.planes; ++q) {
    const int w = plane_w(q), h = plane_h(q);
    if (!processed(q)) {
      if (cudaMemcpy2DAsync(out[q], out_pitch[q], src[q], src_pitch[q], static_cast<size_t>(w) * f_.bytes, h,
                            cudaMemcpyDeviceToDevice, st) != cudaSuccess)
        return -2;
      continue;
    }
    const float* a = acc_ + static_cast<size_t>(acc) * acc_floats_ + acc_off_[q];
    const Conv& c = from_f_[q];
    const bool sub = q == 0 && !f_.full_range;
    const float maxv = static_cast<float>((1 << f_.bits) - 1);
    const float doff_round = c.dst_offset + 0.5f;
    const dim3 grid((w + 127) / 128, h);
    if (f_.bytes == 1)
      k_from_float<uint8_t><<<grid, 128, 0, st>>>(a, stride_, h, static_cast<uint8_t*>(out[q]), out_pitch[q], w, h, sub,
                                                   c.src_offset, c.mul, doff_round, maxv);
    else
      k_from_float<uint16_t><<<grid, 128, 0, st>>>(a, stride_, h, static_cast<uint16_t*>(out[q]), out_pitch[q], w, h,
                                                    sub, c.src_offset, c.mul, doff_round, maxv);
  }
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

}  // namespace bm3dcuda
