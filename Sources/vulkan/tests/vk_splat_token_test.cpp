// SplatFps sources given as device frames (mvcuda_splat_ctx_source_token) against the same sources given in host memory
// (mvcuda_splat_ctx_source): the output frames must be identical (exact=1). Synthetic moving pictures, formats with the
// planes packed in the device frame (read in place) and not packed (copied), sources made by an upload and by a GPU
// kernel, and the error codes.
//   vk_splat_token_test <library>
// With MVCUDA_CACHE_MB=1 the source frames are evicted all the time (the test makes them again on MVCUDA_TOKEN_GONE and
// overwrites freed buffers right away).
#include "mvcuda.h"
#include "dyn_lib.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define FUNCTIONS(X) X(mvcuda_splat_ctx_create) X(mvcuda_splat_ctx_free) X(mvcuda_splat_ctx_has_source)                  \
  X(mvcuda_splat_ctx_source) X(mvcuda_splat_ctx_source_token) X(mvcuda_splat_ctx_frame_start)                           \
  X(mvcuda_splat_ctx_frame_finish) X(mvcuda_frame_upload) X(mvcuda_merge)
#define DECLARE(fn) static decltype(&::fn) p_##fn;
FUNCTIONS(DECLARE)

static const int N = 12; // source pictures
static int failures = 0;

static void check(bool ok, const char *what)
{
  if (!ok)
  {
    std::printf("  FAIL: %s\n", what);
    failures++;
  }
}

struct Picture
{
  std::vector<unsigned char> data;
  void *plane[3];
  int pitch[3];
};

static unsigned hash2(int x, int y)
{
  unsigned h = (unsigned)x * 0x8da6b343u ^ (unsigned)y * 0xd8163841u;
  h ^= h >> 13;
  h *= 0x5bd1e995u;
  return h ^ (h >> 15);
}

// picture q: a textured background moving by (6, 2) per picture and a textured square moving the other way
static Picture make_picture(const MvCudaFrameFormat &f, int q)
{
  Picture pic;
  const int bps = f.bytes_per_sample;
  size_t off[3], total = 0;
  for (int c = 0; c < 3; c++)
  {
    pic.pitch[c] = (c ? f.width / f.x_ratio_uv : f.width) * bps;
    off[c] = total;
    total += (size_t)pic.pitch[c] * (c ? f.height / f.y_ratio_uv : f.height);
  }
  pic.data.resize(total);
  for (int c = 0; c < 3; c++)
  {
    pic.plane[c] = pic.data.data() + off[c];
    const int rx = c ? f.x_ratio_uv : 1, ry = c ? f.y_ratio_uv : 1;
    for (int y = 0; y < f.height / ry; y++)
      for (int x = 0; x < f.width / rx; x++)
      {
        const int X = x * rx, Y = y * ry;
        int u = X - 6 * q, v = Y - 2 * q;
        const int ox = f.width / 2 - 10 * q, oy = f.height / 3 + 4 * q;
        if (X >= ox && X < ox + 200 && Y >= oy && Y < oy + 200)
        {
          u = X - ox + 5000;
          v = Y - oy + 5000;
        }
        int val = 40 + (int)(hash2((u + 4000) >> 4, (v + 4000) >> 4) % 140u) + (int)(hash2(u + 4000 + c, v + 4000) % 24u);
        val <<= f.bits_per_sample - 8;
        unsigned char *p = static_cast<unsigned char *>(pic.plane[c]) + (size_t)y * pic.pitch[c] + (size_t)x * bps;
        if (bps == 1)
          *p = (unsigned char)val;
        else
          *reinterpret_cast<unsigned short *>(p) = (unsigned short)val;
      }
  }
  return pic;
}

static unsigned long long upload(const MvCudaFrameFormat &f, const Picture &pic)
{
  MvCudaTokenHeader h;
  const int rc = p_mvcuda_frame_upload(&f, pic.plane, pic.pitch, 0, 0, &h);
  if (rc)
  {
    std::printf("frame_upload failed: %d\n", rc);
    std::exit(2);
  }
  return h.token;
}

// the same picture as the output of a GPU kernel (the average of a frame with itself)
static unsigned long long through_kernel(const MvCudaFrameFormat &f, unsigned long long t)
{
  const int mode[3] = { 2, 2, 2 }, tail[3] = { f.width, f.width / f.x_ratio_uv, f.width / f.x_ratio_uv };
  MvCudaTokenHeader h;
  const int rc = p_mvcuda_merge(t, t, mode, 0, 0, tail, 0, 0, &h);
  if (rc == MVCUDA_TOKEN_GONE)
    return 0;
  if (rc)
  {
    std::printf("merge failed: %d\n", rc);
    std::exit(2);
  }
  return h.token;
}

// more frames than a thread keeps reachable after their eviction: under a small budget the buffers of older frames are
// free to be written again
static void overwrite_freed(const MvCudaFrameFormat &f, const Picture &junk)
{
  for (int i = 0; i < 10; i++)
    upload(f, junk);
}

// the in-between pictures at phase 0.5 of the pairs 0 .. N - 3 (two frames started ahead, as the filter does); returns
// how often a token had to be made again
static int render(const MvCudaSplatParams &sp, const MvCudaFrameFormat &f, const std::vector<Picture> &src, bool tokens,
  bool small_budget, std::vector<Picture> &out)
{
  void *ctx = p_mvcuda_splat_ctx_create(&sp);
  if (!ctx)
  {
    std::printf("ctx_create failed\n");
    std::exit(2);
  }
  Picture junk = src[0];
  std::memset(junk.data.data(), 0x5a, junk.data.size());
  for (int c = 0; c < 3; c++)
    junk.plane[c] = junk.data.data() + (static_cast<unsigned char *>(src[0].plane[c]) - src[0].data.data());
  // all uploaded up front (odd pictures through a kernel): a small budget evicts the early ones before they are used
  std::vector<unsigned long long> tok(N, 0);
  int remade = 0;
  auto make = [&](int q) {
    unsigned long long t = upload(f, src[q]);
    if (q & 1)
      t = through_kernel(f, t);
    return t;
  };
  if (tokens)
    for (int q = 0; q < N; q++)
      tok[q] = make(q);
  auto source = [&](int q) {
    if (q < 0 || q >= N || p_mvcuda_splat_ctx_has_source(ctx, q))
      return 0;
    if (!tokens)
      return p_mvcuda_splat_ctx_source(ctx, q, src[q].plane, src[q].pitch);
    int rc = p_mvcuda_splat_ctx_source_token(ctx, q, tok[q]);
    if (rc == MVCUDA_TOKEN_GONE)
    {
      remade++;
      tok[q] = make(q);
      rc = p_mvcuda_splat_ctx_source_token(ctx, q, tok[q]);
    }
    if (!rc && small_budget)
      overwrite_freed(f, junk);
    return rc;
  };
  int started = 0, done = 0, built = 0;
  auto finish = [&]() {
    const int rc = p_mvcuda_splat_ctx_frame_finish(ctx, out[done].plane, out[done].pitch);
    done++;
    if (rc == 0)
      built++;
    return rc > 0 ? 0 : rc;
  };
  int rc = 0;
  for (int p = 0; p < N - 2 && !rc; p++)
  {
    for (int q = p - 1; q <= p + 2 && !rc; q++)
      rc = source(q);
    double dadj = 0;
    if (!rc)
      rc = p_mvcuda_splat_ctx_frame_start(ctx, p, 0.5, 1.0, &dadj);
    if (!rc && ++started - done == 2)
      rc = finish();
  }
  while (!rc && done < started)
    rc = finish();
  p_mvcuda_splat_ctx_free(ctx);
  if (rc)
  {
    std::printf("splat failed: rc %d at frame %d\n", rc, done);
    std::exit(2);
  }
  check(built > 0, "no in-between picture was built (all scene cuts)");
  return remade;
}

static void errors(const MvCudaSplatParams &sp, const MvCudaFrameFormat &f, const Picture &pic, bool small_budget)
{
  void *ctx = p_mvcuda_splat_ctx_create(&sp);
  if (!ctx)
  {
    std::printf("ctx_create failed\n");
    std::exit(2);
  }
  check(p_mvcuda_splat_ctx_source_token(ctx, 0, 0x7fffffffffffull) == MVCUDA_TOKEN_GONE, "unknown token");
  check(p_mvcuda_splat_ctx_source_token(ctx, 0, 0) == MVCUDA_TOKEN_GONE, "token 0");
  // wrong size, wrong subsampling, wrong depth
  MvCudaFrameFormat w[3] = { f, f, f };
  w[0].width -= 16;
  w[1].y_ratio_uv = 3 - f.y_ratio_uv;
  w[2].bits_per_sample = f.bits_per_sample == 8 ? 10 : 8;
  w[2].bytes_per_sample = f.bits_per_sample == 8 ? 2 : 1;
  for (int i = 0; i < 3; i++)
    check(p_mvcuda_splat_ctx_source_token(ctx, 0, upload(w[i], make_picture(w[i], 0))) == -4, "wrong format");
  check(!p_mvcuda_splat_ctx_has_source(ctx, 0), "an error left a source behind");
  const unsigned long long good = upload(f, pic);
  if (small_budget)
  {
    overwrite_freed(f, pic);
    check(p_mvcuda_splat_ctx_source_token(ctx, 0, good) == MVCUDA_TOKEN_GONE, "evicted token");
  }
  check(p_mvcuda_splat_ctx_source_token(ctx, 0, upload(f, pic)) == 0, "good token");
  check(p_mvcuda_splat_ctx_has_source(ctx, 0) == 1, "source not there");
  check(p_mvcuda_splat_ctx_source_token(ctx, 0, 0) == 0, "a source that is there");
  p_mvcuda_splat_ctx_free(ctx);
}

int main(int argc, char **argv)
{
#ifdef _WIN32
  SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
#endif
  if (argc < 2)
  {
    std::printf("usage: vk_splat_token_test <library>\n");
    return 1;
  }
  void *lib = dynlib::open(argv[1]);
  if (!lib)
  {
    std::printf("cannot load %s\n", argv[1]);
    return 1;
  }
#define LOAD(fn)                                                                                                        \
  p_##fn = reinterpret_cast<decltype(&::fn)>(dynlib::symbol(lib, #fn));                                                  \
  if (!p_##fn)                                                                                                           \
  {                                                                                                                      \
    std::printf("%s not exported\n", #fn);                                                                               \
    return 1;                                                                                                            \
  }
  FUNCTIONS(LOAD)

  const char *mb = std::getenv("MVCUDA_CACHE_MB");
  const bool small_budget = mb && std::atoi(mb) <= 1;
  struct Case
  {
    const char *name;
    int w, h, bits, sub_w, sub_h;
  };
  const Case cases[] = { { "1920x1080 8-bit 4:2:0", 1920, 1080, 8, 1, 1 }, { "1440x1080 8-bit 4:2:0", 1440, 1080, 8, 1, 1 },
    { "1920x1080 10-bit 4:2:2", 1920, 1080, 10, 1, 0 } };
  for (const Case &c : cases)
  {
    const MvCudaFrameFormat f = { c.w, c.h, 3, c.bits > 8 ? 2 : 1, c.bits, 1 << c.sub_w, 1 << c.sub_h };
    const MvCudaSplatParams sp = { c.w, c.h, 1, nullptr, c.bits, c.sub_w, c.sub_h, 0 };
    std::vector<Picture> src;
    for (int q = 0; q < N; q++)
      src.push_back(make_picture(f, q));
    std::vector<Picture> host, token;
    for (int p = 0; p < N - 2; p++)
    {
      host.push_back(make_picture(f, 0));
      token.push_back(make_picture(f, 0));
      std::memset(host.back().data.data(), 0, host.back().data.size());
      std::memset(token.back().data.data(), 0, token.back().data.size());
    }
    const int before = failures;
    render(sp, f, src, false, small_budget, host);
    const int remade = render(sp, f, src, true, small_budget, token);
    int differ = 0;
    for (int p = 0; p < N - 2; p++)
      differ += host[p].data != token[p].data;
    check(!differ, "token output differs from host output");
    if (small_budget)
      check(remade > 0, "no token had to be made again under the small budget");
    errors(sp, f, src[0], small_budget);
    std::printf("%s: %d of %d in-between frames differ, %d tokens made again: %s\n", c.name, differ, N - 2, remade,
      failures == before ? "ok" : "FAILED");
  }
  std::printf("%s (%d failures)\n", failures ? "FAILED" : "PASSED", failures);
  return failures ? 1 : 0;
}
