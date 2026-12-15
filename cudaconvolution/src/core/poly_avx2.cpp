// AVX2 / FMA3 rows of the design-mode CPU engine (compiled with /arch:AVX2; runtime dispatch in poly.cpp).
// One vfmadd per tap and sample, in ascending tap order: bit-identical to the std::fma loops of poly.cpp.
#include <immintrin.h>

#include <algorithm>
#include <cmath>

namespace cudaconvolution::poly_rows {

// o[x] = fma(c[taps-1], rows[taps-1][x], ... fma(c[0], rows[0][x], 0)), x < w; then clamp [lo, hi]
void v_avx2(const float* const* rows, int taps, const float* c, float* o, int w, float lo, float hi) {
  const __m256 vlo = _mm256_set1_ps(lo), vhi = _mm256_set1_ps(hi);
  int x = 0;
  for (; x + 8 <= w; x += 8) {
    __m256 acc = _mm256_setzero_ps();
    for (int t = 0; t < taps; ++t) acc = _mm256_fmadd_ps(_mm256_set1_ps(c[t]), _mm256_loadu_ps(rows[t] + x), acc);
    _mm256_storeu_ps(o + x, _mm256_min_ps(_mm256_max_ps(acc, vlo), vhi));
  }
  for (; x < w; ++x) {
    __m128 acc = _mm_setzero_ps();
    for (int t = 0; t < taps; ++t) acc = _mm_fmadd_ss(_mm_set_ss(c[t]), _mm_set_ss(rows[t][x]), acc);
    o[x] = std::min(std::max(_mm_cvtss_f32(acc), lo), hi);
  }
}

// o[j] for j < n: output x = x0 + j * xstep reads r[first[x] + t] (clamped to [0, w)) with table row phase[x]
void h_avx2(const float* r, int w, const int* first, const int* phase, const float* table, int taps, int x0, int xstep,
            int n, float* o, float lo, float hi) {
  const __m256 vlo = _mm256_set1_ps(lo), vhi = _mm256_set1_ps(hi);
  const __m256i lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
  auto scalar = [&](int j) {
    const int x = x0 + j * xstep, f = first[x];
    const float* c = table + static_cast<size_t>(phase[x]) * taps;
    __m128 acc = _mm_setzero_ps();
    for (int t = 0; t < taps; ++t) acc = _mm_fmadd_ss(_mm_set_ss(c[t]), _mm_set_ss(r[std::clamp(f + t, 0, w - 1)]), acc);
    o[j] = std::min(std::max(_mm_cvtss_f32(acc), lo), hi);
  };
  int j = 0;
  for (; j + 8 <= n; j += 8) {
    const int xa = x0 + j * xstep, xb = x0 + (j + 7) * xstep;
    if (first[xa] < 0 || first[xb] + taps > w) {  // a window crosses the picture edge
      for (int k = 0; k < 8; ++k) scalar(j + k);
      continue;
    }
    const __m256i xs = _mm256_add_epi32(_mm256_set1_epi32(xa), _mm256_mullo_epi32(lane, _mm256_set1_epi32(xstep)));
    const __m256i f = _mm256_i32gather_epi32(first, xs, 4);
    const __m256i cbase = _mm256_mullo_epi32(_mm256_i32gather_epi32(phase, xs, 4), _mm256_set1_epi32(taps));
    __m256 acc = _mm256_setzero_ps();
    for (int t = 0; t < taps; ++t) {
      const __m256 cv = _mm256_i32gather_ps(table + t, cbase, 4);
      const __m256 sv = _mm256_i32gather_ps(r + t, f, 4);
      acc = _mm256_fmadd_ps(cv, sv, acc);
    }
    _mm256_storeu_ps(o + j, _mm256_min_ps(_mm256_max_ps(acc, vlo), vhi));
  }
  for (; j < n; ++j) scalar(j);
}

}  // namespace cudaconvolution::poly_rows
