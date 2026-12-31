// SplatFps sources and outputs as device frames against the same in host memory: sources given as tokens
// (mvcuda_splat_ctx_source_token) or uploaded as tokens (mvcuda_splat_ctx_source_frame), outputs made as tokens
// (mvcuda_splat_ctx_token_output / _frame_finish_token) and downloaded; the output frames and the scene cut codes must
// be identical (exact=1), also with dropped frames. Synthetic moving pictures with and without a scene change, formats
// with the planes packed in the device frame (used in place) and not packed (copied), sources made by an upload and by a
// GPU kernel, single frames made outside the started queue (mvcuda_splat_ctx_frame_token) between frame_start and
// frame_finish, near the position and far behind it, and the error codes.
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
  X(mvcuda_splat_ctx_frame_finish) X(mvcuda_frame_upload) X(mvcuda_merge) X(mvcuda_splat_ctx_source_frame)             \
  X(mvcuda_splat_ctx_token_output) X(mvcuda_splat_ctx_frame_finish_token) X(mvcuda_frame_download)     \
  X(mvcuda_splat_ctx_frame_token)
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

// picture q: a textured background moving by (6, 2) per picture and a textured square moving the other way; scene 1:
// another texture, inverted
static Picture make_picture(const MvCudaFrameFormat &f, int q, int scene = 0)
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
        int u = X - 6 * q + 30000 * scene, v = Y - 2 * q;
        const int ox = f.width / 2 - 10 * q, oy = f.height / 3 + 4 * q;
        if (X >= ox && X < ox + 200 && Y >= oy && Y < oy + 200)
        {
          u = X - ox + 5000;
          v = Y - oy + 5000;
        }
        int val = 40 + (int)(hash2((u + 4000) >> 4, (v + 4000) >> 4) % 140u) + (int)(hash2(u + 4000 + c, v + 4000) % 24u);
        if (scene)
          val = 255 - val;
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

static void *create(const MvCudaSplatParams &sp)
{
  void *ctx = p_mvcuda_splat_ctx_create(&sp);
  if (!ctx)
  {
    std::printf("ctx_create failed\n");
    std::exit(2);
  }
  return ctx;
}

// the token's frame holds exactly the picture's bytes
static bool holds(unsigned long long token, const Picture &pic)
{
  Picture got = pic;
  std::memset(got.data.data(), 0, got.data.size());
  for (int c = 0; c < 3; c++)
    got.plane[c] = got.data.data() + (static_cast<unsigned char *>(pic.plane[c]) - pic.data.data());
  return p_mvcuda_frame_download(token, got.plane, got.pitch) == 0 && got.data == pic.data;
}

// how the sources get into the context: host planes; tokens made before; uploaded as tokens by the context itself;
// uploaded as tokens by a second context and taken over at once
enum Input { HOST, TOKENS, FRAMES, SHARED };
static const int DROPPED = -100;

struct Result
{
  std::vector<Picture> out; // zero where no picture came out
  std::vector<int> rc;      // per frame: 0 built, 1 / 2 scene cut, DROPPED
  int remade = 0;
};

// the in-between pictures at phase 0.5 of the pairs 0 .. N - 3 (two frames started ahead, as the filter does); drops:
// some frames are finished without output, and once a third frame is started before the first is finished
static Result render(const MvCudaSplatParams &sp, const MvCudaFrameFormat &f, const std::vector<Picture> &src, Input input,
  bool token_out, bool drops, bool small_budget)
{
  void *ctx = create(sp), *feeder = input == SHARED ? create(sp) : nullptr;
  Result res;
  for (int p = 0; p < N - 2; p++)
  {
    res.out.push_back(src[0]);
    Picture &o = res.out.back();
    std::memset(o.data.data(), 0, o.data.size());
    for (int c = 0; c < 3; c++)
      o.plane[c] = o.data.data() + (static_cast<unsigned char *>(src[0].plane[c]) - src[0].data.data());
    res.rc.push_back(DROPPED);
  }
  if (token_out)
    check(p_mvcuda_splat_ctx_token_output(ctx) == 0, "token_output");
  Picture junk = src[0];
  std::memset(junk.data.data(), 0x5a, junk.data.size());
  for (int c = 0; c < 3; c++)
    junk.plane[c] = junk.data.data() + (static_cast<unsigned char *>(src[0].plane[c]) - src[0].data.data());
  // TOKENS: all uploaded up front (odd pictures through a kernel): a small budget evicts the early ones before they are
  // used
  std::vector<unsigned long long> tok(N, 0);
  auto make = [&](int q) {
    unsigned long long t = upload(f, src[q]);
    if (q & 1)
      t = through_kernel(f, t);
    return t;
  };
  if (input == TOKENS)
    for (int q = 0; q < N; q++)
      tok[q] = make(q);
  auto source = [&](int q) {
    if (q < 0 || q >= N || p_mvcuda_splat_ctx_has_source(ctx, q))
      return 0;
    int rc = 0;
    if (input == HOST)
      return p_mvcuda_splat_ctx_source(ctx, q, src[q].plane, src[q].pitch);
    if (input == TOKENS)
    {
      rc = p_mvcuda_splat_ctx_source_token(ctx, q, tok[q]);
      if (rc == MVCUDA_TOKEN_GONE)
      {
        res.remade++;
        tok[q] = make(q);
        rc = p_mvcuda_splat_ctx_source_token(ctx, q, tok[q]);
      }
    }
    else
    {
      MvCudaTokenHeader h = {};
      void *const maker = feeder ? feeder : ctx;
      rc = p_mvcuda_splat_ctx_source_frame(maker, q, src[q].plane, src[q].pitch, 0, q, &h);
      if (rc)
        return rc;
      if (feeder)
        rc = p_mvcuda_splat_ctx_source_token(ctx, q, h.token); // behind the feeder's copy, without a host wait
      else
      {
        const unsigned long long copy = through_kernel(f, h.token); // the pipeline waits for the context's copy
        check(holds(h.token, src[q]), "uploaded source token");
        check(copy && holds(copy, src[q]), "kernel on the uploaded source token");
      }
    }
    if (!rc && small_budget)
      overwrite_freed(f, junk);
    return rc;
  };
  int started = 0, done = 0, built = 0;
  unsigned long long last = 0;
  int last_at = 0;
  auto finish = [&]() {
    const bool drop = drops && done % 4 == 1;
    int rc = 0;
    MvCudaTokenHeader h = {};
    if (!token_out)
      rc = p_mvcuda_splat_ctx_frame_finish(ctx, drop ? nullptr : res.out[done].plane, res.out[done].pitch);
    else
      rc = p_mvcuda_splat_ctx_frame_finish_token(ctx, 7, done, drop ? nullptr : &h);
    if (rc < 0)
      return rc;
    res.rc[done] = rc ? rc : drop ? DROPPED : 0;
    if (!rc && !drop)
    {
      built++;
      if (token_out)
      {
        check(h.magic == MVCUDA_TOKEN_MAGIC && h.producer == 7 && h.frame == done, "output token header");
        check(p_mvcuda_frame_download(h.token, res.out[done].plane, res.out[done].pitch) == 0, "output download");
        last = h.token;
        last_at = done;
      }
    }
    done++;
    return 0;
  };
  int rc = 0;
  for (int p = 0; p < N - 2 && !rc; p++)
  {
    for (int q = p - 1; q <= p + 2 && !rc; q++)
      rc = source(q);
    double dadj = 0;
    if (!rc && started - done == 2)
      done++; // this start drops the oldest
    if (!rc)
      rc = p_mvcuda_splat_ctx_frame_start(ctx, p, 0.5, 1.0, &dadj);
    if (!rc && ++started - done == 2 && !(drops && p == 6))
      rc = finish();
  }
  while (!rc && done < started)
    rc = finish();
  p_mvcuda_splat_ctx_free(ctx);
  p_mvcuda_splat_ctx_free(feeder);
  if (rc)
  {
    std::printf("splat failed: rc %d at frame %d\n", rc, done);
    std::exit(2);
  }
  // an output token outlives its context
  if (token_out && last)
    check(holds(last, res.out[last_at]), "output token after the context is gone");
  check(built > 0, "no in-between picture was built (all scene cuts)");
  return res;
}

// frames p and p + 1 (p = 1, 3, 5, 7) are started, then single frames are made with frame_token before the two are
// finished: the frame p - 1, and from p = 5 on also frames far behind, whose sources push the current ones out of the
// context. Every one must equal the frame made in order (ref). Returns the number that differ; singles counts them.
static int outside_queue(const MvCudaSplatParams &sp, const std::vector<Picture> &src, const Result &ref, bool token_out,
  int &singles)
{
  void *ctx = create(sp);
  if (token_out)
    check(p_mvcuda_splat_ctx_token_output(ctx) == 0, "token_output");
  auto sources = [&](int p) {
    for (int q = p - 1; q <= p + 2; q++)
      if (q >= 0 && !p_mvcuda_splat_ctx_has_source(ctx, q))
        check(p_mvcuda_splat_ctx_source(ctx, q, src[q].plane, src[q].pitch) == 0, "source");
  };
  Picture o = src[0];
  for (int c = 0; c < 3; c++)
    o.plane[c] = o.data.data() + (static_cast<unsigned char *>(src[0].plane[c]) - src[0].data.data());
  auto differs = [&](int p, int rc) {
    return (rc != ref.rc[p] || (!rc && o.data != ref.out[p].data)) ? 1 : 0;
  };
  int differ = 0;
  double dadj = 0;
  for (int p = 1; p <= 7; p += 2)
  {
    for (int i = 0; i < 2; i++)
    {
      sources(p + i);
      check(p_mvcuda_splat_ctx_frame_start(ctx, p + i, 0.5, 1.0, &dadj) == 0, "frame_start");
    }
    std::vector<int> made = { p - 1 };
    if (p >= 5)
      made.push_back(0);
    if (p >= 7)
      made.push_back(5); // the scene change of the sequence that has one
    for (int r : made)
    {
      sources(r);
      MvCudaTokenHeader h = {};
      const int rc = p_mvcuda_splat_ctx_frame_token(ctx, r, 0.5, 1.0, 9, r, &h);
      check(rc >= 0, "frame_token");
      if (!rc)
      {
        check(h.magic == MVCUDA_TOKEN_MAGIC && h.producer == 9 && h.frame == r, "frame_token header");
        check(p_mvcuda_frame_download(h.token, o.plane, o.pitch) == 0, "frame_token download");
      }
      else
        check(h.magic == 0, "frame_token wrote a header at a scene cut");
      differ += differs(r, rc);
      singles++;
    }
    for (int i = 0; i < 2; i++)
    {
      MvCudaTokenHeader h = {};
      int rc = token_out ? p_mvcuda_splat_ctx_frame_finish_token(ctx, 7, p + i, &h)
                         : p_mvcuda_splat_ctx_frame_finish(ctx, o.plane, o.pitch);
      check(rc >= 0, "finish");
      if (!rc && token_out)
        check(p_mvcuda_frame_download(h.token, o.plane, o.pitch) == 0, "output download");
      differ += differs(p + i, rc);
    }
  }
  // the last frames made far behind have pushed out the sources of pair 8, whose fields may still be there
  check(!p_mvcuda_splat_ctx_has_source(ctx, 8), "source 8 is still there");
  MvCudaTokenHeader h = {};
  check(p_mvcuda_splat_ctx_frame_start(ctx, 8, 0.5, 1.0, &dadj) == -4, "frame_start without its sources");
  check(p_mvcuda_splat_ctx_frame_token(ctx, 8, 0.5, 1.0, 9, 8, &h) == -4, "frame_token without its sources");
  p_mvcuda_splat_ctx_free(ctx);
  return differ;
}

static void errors(const MvCudaSplatParams &sp, const MvCudaFrameFormat &f, const std::vector<Picture> &src,
  bool small_budget)
{
  const Picture &pic = src[0];
  void *ctx = create(sp);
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
  // source_frame: a token for a source that is there already; without a header it is source()
  MvCudaTokenHeader h = {};
  check(p_mvcuda_splat_ctx_source_frame(ctx, 0, src[0].plane, src[0].pitch, 0, 0, &h) == 0 && holds(h.token, src[0]),
    "source_frame of a source that is there");
  check(p_mvcuda_splat_ctx_source_frame(ctx, 1, src[1].plane, src[1].pitch, 0, 1, nullptr) == 0 &&
      p_mvcuda_splat_ctx_has_source(ctx, 1) == 1, "source_frame without a header");
  check(p_mvcuda_splat_ctx_source(ctx, 2, src[2].plane, src[2].pitch) == 0, "source 2");
  // host output mode
  check(p_mvcuda_splat_ctx_frame_finish_token(ctx, 0, 0, &h) == -4, "frame_finish_token without token_output");
  double dadj = 0;
  check(p_mvcuda_splat_ctx_frame_start(ctx, 0, 0.5, 1.0, &dadj) == 0, "frame_start");
  check(p_mvcuda_splat_ctx_token_output(ctx) == -4, "token_output after a frame_start");
  p_mvcuda_splat_ctx_free(ctx); // with a started frame
  // token output mode
  ctx = create(sp);
  check(p_mvcuda_splat_ctx_token_output(ctx) == 0, "token_output");
  check(p_mvcuda_splat_ctx_frame_finish_token(ctx, 0, 0, &h) == -4, "nothing started");
  for (int q = 0; q < 3; q++)
    check(p_mvcuda_splat_ctx_source(ctx, q, src[q].plane, src[q].pitch) == 0, "source");
  check(p_mvcuda_splat_ctx_frame_start(ctx, 0, 0.5, 1.0, &dadj) == 0, "frame_start");
  Picture o = pic;
  for (int c = 0; c < 3; c++)
    o.plane[c] = o.data.data() + (static_cast<unsigned char *>(pic.plane[c]) - pic.data.data());
  check(p_mvcuda_splat_ctx_frame_finish(ctx, o.plane, o.pitch) == -4, "frame_finish in token mode");
  check(p_mvcuda_splat_ctx_frame_finish_token(ctx, 0, 0, &h) == 0, "the frame is still there");
  check(p_mvcuda_splat_ctx_frame_token(ctx, 0, 0.5, 1.0, 0, 0, nullptr) == -4, "frame_token without a header");
  check(p_mvcuda_splat_ctx_frame_token(ctx, -1, 0.5, 1.0, 0, 0, &h) == -4, "frame_token before the clip");
  check(p_mvcuda_splat_ctx_frame_token(ctx, 5, 0.5, 1.0, 0, 0, &h) == -4, "frame_token without sources");
  check(p_mvcuda_splat_ctx_frame_finish_token(ctx, 0, 0, &h) == -4, "frame_token started a frame");
  check(p_mvcuda_splat_ctx_frame_start(ctx, 0, 0.5, 1.0, &dadj) == 0, "frame_start");
  p_mvcuda_splat_ctx_free(ctx); // with a started frame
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
    std::vector<Picture> src, cut_src;
    for (int q = 0; q < N; q++)
    {
      src.push_back(make_picture(f, q));
      cut_src.push_back(q < N / 2 ? src.back() : make_picture(f, q, 1));
      for (int k = 0; k < 3; k++) // the planes of a copied picture point into the copy
        cut_src[q].plane[k] = cut_src[q].data.data() +
          (static_cast<unsigned char *>(src[0].plane[k]) - src[0].data.data());
    }
    const int before = failures;
    int remade = 0, cuts = 0, runs = 0, differ = 0, singles = 0;
    // the pictures and codes of every variant against host sources and host output
    for (int seq = 0; seq < 2; seq++)
      for (int drops = 0; drops < 2; drops++)
      {
        const std::vector<Picture> &s = seq ? cut_src : src;
        const Result host = render(sp, f, s, HOST, false, drops != 0, small_budget);
        for (int rc : host.rc)
          cuts += seq && rc > 0;
        struct Variant { Input input; bool token_out; };
        const Variant variants[] = { { TOKENS, false }, { HOST, true }, { TOKENS, true }, { FRAMES, false },
          { FRAMES, true }, { SHARED, true } };
        for (const Variant &v : variants)
        {
          const Result got = render(sp, f, s, v.input, v.token_out, drops != 0, small_budget);
          int d = 0;
          for (int p = 0; p < N - 2; p++)
            d += host.out[p].data != got.out[p].data || host.rc[p] != got.rc[p];
          if (d)
            std::printf("  scene cut %d drops %d input %d token_out %d: %d frames differ\n", seq, drops, v.input,
              v.token_out, d);
          differ += d;
          remade += got.remade;
          runs++;
        }
        if (!drops)
          for (int token_out = 0; token_out < 2; token_out++)
          {
            const int d = outside_queue(sp, s, host, token_out != 0, singles);
            if (d)
              std::printf("  scene cut %d frame_token token_out %d: %d frames differ\n", seq, token_out, d);
            differ += d;
          }
      }
    check(!differ, "device frame output differs from host output");
    check(cuts > 0, "no scene cut in the sequence with a scene change");
    if (small_budget)
      check(remade > 0, "no token had to be made again under the small budget");
    errors(sp, f, src, small_budget);
    std::printf("%s: %d frames differ in %d runs of %d and %d single frames, %d scene cuts, %d tokens made again: %s\n",
      c.name, differ, runs, N - 2, singles, cuts, remade, failures == before ? "ok" : "FAILED");
  }
  std::printf("%s (%d failures)\n", failures ? "FAILED" : "PASSED", failures);
  return failures ? 1 : 0;
}
