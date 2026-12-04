// Timing-only benchmark of a minimal integer-pel block motion search (luma, AVX2).
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <thread>
#include <vector>

static const int W = 1920, H = 1080, PAD = 64, BS = 16, STEP = 8;
static const int NBX = (W - BS) / STEP + 1, NBY = (H - BS) / STEP + 1;
static const int RS = W + 2 * PAD;               // padded reference stride
static const int K = 8, TW = 8, TH = 4;          // candidates, tile size in blocks

static std::vector<uint8_t> cur, refp;
static std::vector<uint32_t> best;               // per block: sad<<8 | position index (low 8 bits; truncated)
static std::vector<uint32_t> bestSad;

static inline uint32_t hsh(uint32_t x) { x ^= x >> 16; x *= 0x7feb352d; x ^= x >> 15; x *= 0x846ca68b; x ^= x >> 16; return x; }
static inline void cand(uint32_t a, uint32_t b, int k, int& dx, int& dy) {
  uint32_t h = hsh(a * 73856093u ^ b * 19349663u ^ (uint32_t)k * 83492791u);
  dx = (int)(h % 49) - 24; dy = (int)((h >> 8) % 49) - 24;
}
static inline const uint8_t* refAt(int x, int y) { return &refp[(size_t)(y + PAD) * RS + x + PAD]; }

static inline uint32_t hsum(__m256i a) {
  __m128i s = _mm_add_epi64(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
  return (uint32_t)(_mm_cvtsi128_si32(s) + _mm_extract_epi32(s, 2));
}
// 16x16 SAD, two rows per register
struct Blk { __m256i c[8]; };
static inline void loadBlk(Blk& b, const uint8_t* p, int stride) {
  for (int i = 0; i < 8; i++)
    b.c[i] = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(p + 2 * i * stride))),
                                     _mm_loadu_si128((const __m128i*)(p + (2 * i + 1) * stride)), 1);
}
static inline uint32_t sad16(const Blk& b, const uint8_t* r) {
  __m256i acc = _mm256_setzero_si256();
  for (int i = 0; i < 8; i++) {
    __m256i v = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(r + 2 * i * RS))),
                                        _mm_loadu_si128((const __m128i*)(r + (2 * i + 1) * RS)), 1);
    acc = _mm256_add_epi64(acc, _mm256_sad_epu8(b.c[i], v));
  }
  return hsum(acc);
}
// 8x8 SAD, four rows per 256-bit register
static inline __m256i ld4(const uint8_t* p, int s) {
  __m128i lo = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)p), _mm_loadl_epi64((const __m128i*)(p + s)));
  __m128i hi = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(p + 2 * s)), _mm_loadl_epi64((const __m128i*)(p + 3 * s)));
  return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}
static inline uint32_t sad8(const uint8_t* c, const uint8_t* r) {
  __m256i a = _mm256_add_epi64(_mm256_sad_epu8(ld4(c, W), ld4(r, RS)),
                               _mm256_sad_epu8(ld4(c + 4 * W, W), ld4(r + 4 * RS, RS)));
  return hsum(a);
}

// A (nc=8, r=1) and B (nc=1, r=4): one block row
static void rowAB(int by, int nc, int r) {
  for (int bx = 0; bx < NBX; bx++) {
    Blk b; loadBlk(b, &cur[(size_t)by * STEP * W + bx * STEP], W);
    uint32_t mn = ~0u, mi = 0; int x0 = bx * STEP, y0 = by * STEP;
    for (int k = 0; k < nc; k++) {
      int dx, dy; cand(bx, by, k, dx, dy);
      for (int j = -r; j <= r; j++) for (int i = -r; i <= r; i++) {
        uint32_t s = sad16(b, refAt(x0 + dx + i, y0 + dy + j));
        if (s < mn) { mn = s; mi = (uint32_t)(k * 256 + (j + r) * 16 + i + r); }
      }
    }
    bestSad[by * NBX + bx] = mn; best[by * NBX + bx] = mi;
  }
}
// C: tile of TW x TH blocks, shared candidates, 8x8 cell SADs computed once per displacement
static void tileC(int tx, int ty) {
  int bx0 = tx * TW, by0 = ty * TH;
  int nbx = std::min(TW, NBX - bx0), nby = std::min(TH, NBY - by0);
  int ncx = nbx + 1, ncy = nby + 1;
  uint32_t mn[TW * TH], mi[TW * TH]; std::fill(mn, mn + TW * TH, ~0u); std::fill(mi, mi + TW * TH, 0u);
  uint32_t cs[(TW + 1) * (TH + 1)];
  for (int k = 0; k < K; k++) {
    int dx, dy; cand(tx, ty, k, dx, dy);
    for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
      for (int cy = 0; cy < ncy; cy++) for (int cx = 0; cx < ncx; cx++) {
        int x = (bx0 + cx) * STEP, y = (by0 + cy) * STEP;
        cs[cy * (TW + 1) + cx] = sad8(&cur[(size_t)y * W + x], refAt(x + dx + i, y + dy + j));
      }
      for (int by = 0; by < nby; by++) for (int bx = 0; bx < nbx; bx++) {
        const uint32_t* c = &cs[by * (TW + 1) + bx];
        uint32_t s = c[0] + c[1] + c[TW + 1] + c[TW + 2];
        if (s < mn[by * TW + bx]) { mn[by * TW + bx] = s; mi[by * TW + bx] = (uint32_t)(k * 256 + (j + 1) * 16 + i + 1); }
      }
    }
  }
  for (int by = 0; by < nby; by++) for (int bx = 0; bx < nbx; bx++) {
    bestSad[(by0 + by) * NBX + bx0 + bx] = mn[by * TW + bx]; best[(by0 + by) * NBX + bx0 + bx] = mi[by * TW + bx];
  }
}

// persistent spin pool; job(index) over [0,n) with dynamic assignment
struct Pool {
  int nt; std::vector<std::thread> th; std::atomic<int> gen{0}, next{0}, done{0}, n{0}; std::atomic<bool> quit{false};
  std::function<void(int)> job;
  explicit Pool(int t) : nt(t) {
    for (int i = 1; i < nt; i++) th.emplace_back([this] { int seen = 0;
      for (;;) { while (gen.load(std::memory_order_acquire) == seen && !quit) _mm_pause();
        if (quit) return; seen = gen.load(); work(); done.fetch_add(1); } });
  }
  void work() { for (int i; (i = next.fetch_add(1)) < n.load();) job(i); }
  void run(int cnt, std::function<void(int)> f) {
    job = std::move(f); n = cnt; next = 0; done = 0; gen.fetch_add(1, std::memory_order_release);
    work(); while (done.load() < nt - 1) _mm_pause();
  }
  ~Pool() { quit = true; for (auto& t : th) t.join(); }
};

int main(int argc, char** argv) {
  const char* path = argc > 1 ? argv[1] : "C:\\dev\\mvtools\\profile\\gns\\frames\\dancers3.gray";
  FILE* f = fopen(path, "rb"); if (!f) { puts("cannot open frames"); return 1; }
  size_t fs = (size_t)W * H; std::vector<uint8_t> f0(fs), f1(fs);
  if (fread(f0.data(), 1, fs, f) != fs || fread(f1.data(), 1, fs, f) != fs) { puts("short read"); return 1; }
  fclose(f);
  cur = f1; refp.assign((size_t)RS * (H + 2 * PAD), 0);
  for (int y = -PAD; y < H + PAD; y++) for (int x = -PAD; x < W + PAD; x++)
    refp[(size_t)(y + PAD) * RS + x + PAD] = f0[(size_t)std::clamp(y, 0, H - 1) * W + std::clamp(x, 0, W - 1)];
  best.resize(NBX * NBY); bestSad.resize(NBX * NBY);
  int ntx = (NBX + TW - 1) / TW, nty = (NBY + TH - 1) / TH;
  printf("blocks %dx%d=%d tiles %dx%d\n", NBX, NBY, NBX * NBY, ntx, nty);
  double blocks = (double)NBX * NBY;
  struct V { const char* name; double pos; double diffs; };
  // C computes cell SADs for (nbx+1)x(nby+1) cells per tile and displacement
  double cellsC = 0; for (int ty = 0; ty < nty; ty++) for (int tx = 0; tx < ntx; tx++)
    cellsC += (double)(std::min(TW, NBX - tx * TW) + 1) * (std::min(TH, NBY - ty * TH) + 1);
  V vs[3] = {{"A", 72, blocks * 72 * 256}, {"B", 81, blocks * 81 * 256}, {"C", 72, cellsC * 72 * 64}};
  int thr[2] = {1, 24};
  for (int vi = 0; vi < 3; vi++) for (int ti = 0; ti < 2; ti++) {
    Pool pool(thr[ti]);
    auto once = [&] {
      if (vi == 0) pool.run(NBY, [](int by) { rowAB(by, K, 1); });
      else if (vi == 1) pool.run(NBY, [](int by) { rowAB(by, 1, 4); });
      else pool.run(ntx * nty, [ntx](int t) { tileC(t % ntx, t / ntx); });
    };
    once();  // warm up
    std::vector<double> ms; auto t0 = std::chrono::steady_clock::now(); double tot = 0;
    while (tot < 1.5 || ms.size() < 5) {
      auto a = std::chrono::steady_clock::now(); once(); auto b = std::chrono::steady_clock::now();
      ms.push_back(std::chrono::duration<double, std::milli>(b - a).count());
      tot = std::chrono::duration<double>(b - t0).count();
    }
    std::sort(ms.begin(), ms.end());
    uint64_t cs = 0; for (size_t i = 0; i < best.size(); i++) cs = cs * 1000003u + bestSad[i] * 31u + best[i];
    printf("%s threads=%2d median %8.3f ms (min %.3f, n=%zu) pos/block %.0f absdiffs/search %.3e checksum %016llx\n",
           vs[vi].name, thr[ti], ms[ms.size() / 2], ms[0], ms.size(), vs[vi].pos, vs[vi].diffs, (unsigned long long)cs);
  }
  return 0;
}
