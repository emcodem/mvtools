// Reference for CudaBM3D, built the straightforward way: the upstream VapourSynth BM3D host flow (one kernel per output
// window, its 2r+1 frames uploaded, estimates copied back) and the upstream VAggregate on the CPU, with AviSynth+
// ConvertBits(32) / ConvertBits(bits) on the CPU (C for int -> float, the AVX2 fma form for float -> int). The plugin's
// output must equal this bit for bit when extractor_exp makes the kernel's float sums order-independent.
//
// ref_check <in.raw> <out.raw> <width> <height> <frames> <bits> <xr> <yr> <full 0/1> <radius> <sigma Y> <sigma U>
//           <sigma V> <block_step> <bm_range> <ps_num> <ps_range> <extractor_exp> [ref.raw]
// Raw files: planar Y, U, V per frame, 16-bit little endian (bits > 8) or 8-bit samples, no padding.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>

#include "bm3d_kernel.h"

static void ck(cudaError_t e, const char* w) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
    std::exit(2);
  }
}

struct Conv {
  int src_offset_i;
  float src_offset, mul, dst_offset;
};

// AviSynth+ get_bits_conv_constants, copied
static Conv conv(bool chroma, bool fulls, bool fulld, int sb, int db) {
  Conv d{};
  d.src_offset = 0.0f;
  d.mul = 1.0f;
  d.dst_offset = 0.0f;
  float src_span = 1.0f, dst_span = 1.0f;
  if (sb != db || fulls != fulld) {
    if (chroma) {
      d.src_offset = (sb == 32) ? 0.0f : (1 << (sb - 1));
      d.dst_offset = (db == 32) ? 0.0f : (1 << (db - 1));
      src_span = (sb == 32) ? (fulls ? 0.5f : 112 / 255.0f) : (fulls ? (float)((1 << sb) - 1) / 2.0f : (float)(112 << (sb - 8)));
      dst_span = (db == 32) ? (fulld ? 0.5f : 112 / 255.0f) : (fulld ? (float)((1 << db) - 1) / 2.0f : (float)(112 << (db - 8)));
    } else {
      d.src_offset = (sb == 32) ? (fulls ? 0 : 16.0f / 255) : (fulls ? 0 : (16 << (sb - 8)));
      d.dst_offset = (db == 32) ? (fulld ? 0 : 16.0f / 255) : (fulld ? 0 : (16 << (db - 8)));
      src_span = (sb == 32) ? (fulls ? 1.0f : 219 / 255.0f) : (fulls ? ((1 << sb) - 1) : (219 << (sb - 8)));
      dst_span = (db == 32) ? (fulld ? 1.0f : 219 / 255.0f) : (fulld ? ((1 << db) - 1) : (219 << (db - 8)));
    }
  }
  d.mul = dst_span / src_span;
  d.src_offset_i = (int)d.src_offset;
  return d;
}

int main(int argc, char** argv) {
  if (argc < 19) {
    std::fprintf(stderr, "usage: see the header of ref_check.cu\n");
    return 1;
  }
  const char* in_path = argv[1];
  const char* out_path = argv[2];
  const int W = std::atoi(argv[3]), H = std::atoi(argv[4]), N = std::atoi(argv[5]), bits = std::atoi(argv[6]);
  const int xr = std::atoi(argv[7]), yr = std::atoi(argv[8]);
  const bool full = std::atoi(argv[9]) != 0;
  const int r = std::atoi(argv[10]);
  float sigma[3] = {(float)std::atof(argv[11]), (float)std::atof(argv[12]), (float)std::atof(argv[13])};
  const int block_step = std::atoi(argv[14]), bm_range = std::atoi(argv[15]), ps_num = std::atoi(argv[16]),
            ps_range = std::atoi(argv[17]), ext_exp = std::atoi(argv[18]);
  const char* ref_path = argc > 19 ? argv[19] : nullptr;
  const bool final_ = ref_path != nullptr;
  const int bytes = bits > 8 ? 2 : 1;
  const int pw[3] = {W, W / xr, W / xr}, ph[3] = {H, H / yr, H / yr};
  size_t frame_samples = 0, poff[3];
  for (int q = 0; q < 3; ++q) poff[q] = frame_samples, frame_samples += (size_t)pw[q] * ph[q];

  auto load = [&](const char* path) {
    std::vector<float> f[3];  // float planes per frame, after ConvertBits(32)
    FILE* fp = std::fopen(path, "rb");
    if (!fp) { std::fprintf(stderr, "cannot open %s\n", path); std::exit(1); }
    std::vector<uint8_t> buf(frame_samples * bytes);
    std::vector<std::vector<float>> frames(N);
    std::vector<std::vector<uint16_t>> ints(N);
    for (int n = 0; n < N; ++n) {
      if (std::fread(buf.data(), 1, buf.size(), fp) != buf.size()) { std::fprintf(stderr, "short read %s\n", path); std::exit(1); }
      frames[n].resize(frame_samples);
      ints[n].resize(frame_samples);
      for (int q = 0; q < 3; ++q) {
        const Conv c = conv(q > 0, full, full, bits, 32);
        for (size_t i = 0; i < (size_t)pw[q] * ph[q]; ++i) {
          const size_t k = poff[q] + i;
          const int v = bytes == 2 ? (buf[2 * k] | (buf[2 * k + 1] << 8)) : buf[k];
          ints[n][k] = (uint16_t)v;
          const float pixel = (v - c.src_offset_i) * c.mul + c.dst_offset;  // convert_uintN_to_float_c
          frames[n][k] = pixel;
        }
      }
    }
    std::fclose(fp);
    return std::make_pair(frames, ints);
  };
  auto [src, src_int] = load(in_path);
  std::vector<std::vector<float>> ref;
  if (final_) ref = load(ref_path).first;

  for (int q = 0; q < 3; ++q) {
    if (sigma[q] < 1.1920929e-07f) sigma[q] = 0.0f;
  }
  float sigma_k[3];
  for (int q = 0; q < 3; ++q) sigma_k[q] = sigma[q] * ((3.0f / 4.0f) / 255.0f * 64.0f * (final_ ? 1.0f : 2.7f));
  const float extractor = ext_exp ? std::ldexp(1.0f, ext_exp) : 0.0f;

  const int tw = 2 * r + 1;
  const int stride = W;  // the host layout; the device copy uses the same stride
  float *d_src = nullptr, *d_res = nullptr;
  ck(cudaMalloc(&d_src, sizeof(float) * (final_ ? 2 : 1) * tw * (size_t)H * stride), "malloc src");
  ck(cudaMalloc(&d_res, sizeof(float) * tw * 2 * (size_t)H * stride), "malloc res");

  // the upstream BM3D frame c of plane q: [tw][2][h][stride], cached
  std::map<std::pair<int, int>, std::vector<float>> bm3d_frames;
  auto bm3d_frame = [&](int c, int q) -> const std::vector<float>& {
    auto key = std::make_pair(c, q);
    if (auto it = bm3d_frames.find(key); it != bm3d_frames.end()) return it->second;
    const int w = pw[q], h = ph[q];
    const size_t n = (size_t)h * stride;
    std::vector<float> host((final_ ? 2 : 1) * tw * n, 0.0f);
    for (int o = 0; o < (final_ ? 2 : 1); ++o)
      for (int z = 0; z < tw; ++z) {
        const int f = std::clamp(c - r + z, 0, N - 1);  // VapourSynth requests clamp the frame numbers
        const std::vector<float>& fr = o ? ref[f] : src[f];
        for (int y = 0; y < h; ++y)
          std::memcpy(&host[(o * tw + z) * n + (size_t)y * stride], &fr[poff[q] + (size_t)y * w], w * sizeof(float));
      }
    ck(cudaMemcpy(d_src, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice), "HtoD");
    ck(cudaMemset(d_res, 0, sizeof(float) * tw * 2 * n), "memset");
    if (bm3d_launch(nullptr, d_res, d_src, w, h, stride, sigma_k[q], block_step, bm_range, r, ps_num, ps_range, false,
                    0.0f, 0.0f, final_, extractor))
      ck(cudaGetLastError(), "launch");
    std::vector<float> res(tw * 2 * n);
    ck(cudaMemcpy(res.data(), d_res, res.size() * sizeof(float), cudaMemcpyDeviceToHost), "DtoH");
    return bm3d_frames.emplace(key, std::move(res)).first->second;
  };

  FILE* out = std::fopen(out_path, "wb");
  if (!out) { std::fprintf(stderr, "cannot open %s\n", out_path); return 1; }
  std::vector<uint8_t> obuf(frame_samples * bytes);
  const float maxv = (float)((1 << bits) - 1);
  for (int n = 0; n < N; ++n) {
    // drop the estimates no later output needs (never while pointers into the cache are in use)
    for (auto it = bm3d_frames.begin(); it != bm3d_frames.end();)
      it = it->first.first < n - r - 1 ? bm3d_frames.erase(it) : std::next(it);
    for (int q = 0; q < 3; ++q) {
      const int w = pw[q], h = ph[q];
      auto put = [&](size_t i, int v) {
        const size_t k = poff[q] + i;
        if (bytes == 2) obuf[2 * k] = (uint8_t)v, obuf[2 * k + 1] = (uint8_t)(v >> 8);
        else obuf[k] = (uint8_t)v;
      };
      if (sigma[q] == 0.0f) {
        for (size_t i = 0; i < (size_t)w * h; ++i) put(i, src_int[n][poff[q] + i]);
        continue;
      }
      // upstream VAggregate (replication padding)
      std::vector<const float*> srcps;
      for (int i = n - r; i <= n + r; ++i) srcps.push_back(bm3d_frame(std::clamp(i, 0, N - 1), q).data());
      std::vector<float> buffer(2 * (size_t)w);
      const Conv c = conv(q > 0, full, full, 32, bits);
      const float dst_offset_plus_round = c.dst_offset + 0.5f;
      for (int y = 0; y < h; ++y) {
        std::fill(buffer.begin(), buffer.end(), 0.0f);
        for (int i = 0; i < tw; ++i) {
          const float* agg = srcps[i] + ((size_t)std::clamp(2 * r - i, n - N + 1 + r, n + r) * 2 * h + y) * stride;
          for (int x = 0; x < w; ++x) buffer[x] += agg[x];
          agg += (size_t)h * stride;
          for (int x = 0; x < w; ++x) buffer[w + x] += agg[x];
        }
        for (int x = 0; x < w; ++x) {
          float v = buffer[x] / buffer[w + x];
          // ConvertBits(bits), AVX2 path: sub (luma limited), fma, clamp in float, truncate
          if (q == 0 && !full) v = v - c.src_offset;
          v = std::fmaf(v, c.mul, dst_offset_plus_round);
          v = std::isnan(v) ? maxv : std::min(v, maxv);
          v = std::max(v, 0.0f);
          put((size_t)y * w + x, (int)v);
        }
      }
    }
    std::fwrite(obuf.data(), 1, obuf.size(), out);
  }
  std::fclose(out);
  std::printf("ref_check: %d frames written\n", N);
  return 0;
}
