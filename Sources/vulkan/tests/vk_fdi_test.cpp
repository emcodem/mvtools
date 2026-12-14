// FixedDeint output passes through the host-memory test entry of the GPU library (mvcuda_fdi_pass_host).
//   vk_fdi_test <library> <clip dir> <W> <H> <422|420> <tag> <mode> [args]
//   check <first n> <count> <out dir>   writes <out dir>\s3_<stage>.yuv (count frames each, frame k = n first + k) for the
//                                       stages deg1 b1 l1 rs sl1 (pass 1), stb out (pass 2 with C from fq_<tag>_L2_sl1.yuv),
//                                       outc (pass 2 with C from our own pass 1) and copy (debug stage 9, pass 1)
//   copy <first n> <count> <out dir>    only the copy stage (needs no reference dumps; a synthetic input when
//                                       <clip dir>\nn.yuv is missing)
//   time <n> <iters> <repeats>          device-resident timing: pass 1 and pass 2, `iters` dispatches x `repeats`
//   scheck <first n> <count> <out dir> [dbg list]
//                                       search side (mvcuda_fdi_search_host), writes <out dir>\s3s_s16.u16 (debug stage 1),
//                                       s3s_pyr.u16 (2), s3s_sr.u8 (6) with count frames each (frame k = n first + k) and,
//                                       for the stages 3 / 4 / 5 (b0, r0, g) of the frames that have
//                                       fq_<tag>_dbgsr_<n>.u8, s3s_dbgsr_<n>.u8; dbg list default "1,2,6"
//   stime <n> <iters> <repeats>         search side timing: ms per production set, `repeats` runs and the median, then the
//                                       time of each stage dispatch alone (temporal input: fq_<tag>_bq.i32 frame n - 1)
//   chain <first n> <count> <out dir>   closed-loop search from frame 0, then the output passes with the searched vectors
//                                       (use flags from the counts): writes <out dir>\s3s_out.yuv (frame k = n first + k)
//   vcheck <first n> <count> <out dir> open|closed
//                                       search side vectors. open: temporal input = fq_<tag>_bq.i32 frame n - 1 of the
//                                       reference dump; for the frames that have fq_<tag>_lv_<n>.i32 the level blob
//                                       (debug stage 7) is written to s3s_lv_<n>.i32. closed: temporal input = our own bq of frame n - 1
//                                       (first must be 0; frame 0 is not written). Both write s3s_bq.i32 / s3s_fq.i32 / s3s_vb.i32 / s3s_vf.i32 (frames
//                                       first ..) and s3s_cnt.txt ("n cb cf" per frame)
//   gcheck <search clip file> <first n> <count> <out dir>
//                                       QTGMC Slow's motion search (public parallel-search entry, one pair call per
//                                       frame pair) on the Y planes of the file (*.u8: Y only, else planar frames of
//                                       the clip's format), frames first .. first + count - 1: writes <out dir>\g1_b.bin
//                                       / g1_f.bin in the vector-clip layout (256-byte header, zeros here, + payload)
//   qcheck <first n> <count> <out dir>  QTGMC Slow's search clip on the device (library token entries) from the Y planes
//                                       of <clip dir>\src.yuv (top field first): writes <out dir>\qsc.u8 (all bob
//                                       frames, Y only), then the gcheck search on its frames first .. first + count - 1
//   qtime <reps>                        ms per search-clip frame (bob + chain, call wall time, 16 frames per pass)
//   qchain <first n> <count> <out dir>  the whole chain on device frames: qcheck's search clip from src.yuv, the pair
//                                       searches, the output passes (device-frame entry) on nn.yuv with the level-0
//                                       vectors: writes <out dir>\qc_out.yuv (frame k = n first + k) and qc_use.txt
//   qctime <reps>                       ms per output frame of qchain (16 frames, production order) and per stage
// Inputs: frames from <clip dir>\nn.yuv (8-bit planar), vectors from <clip dir>\fq_<tag>_vb.i32 / _vf.i32 (all frames,
// int32 (BY, BX, 3) each).
#include "mvcuda.h"
#include "dyn_lib.h"
#include "Resample.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace
{
  const int T0 = 4; // frame index of the first frame of the reference dumps

  struct Ctx
  {
    decltype(&mvcuda_fdi_pass_host) pass = nullptr;
    decltype(&mvcuda_fdi_halfpel_ms) hp_ms = nullptr;
    decltype(&mvcuda_fdi_search_host) search = nullptr;
    decltype(&mvcuda_fdi_search_stage_ms) stage_ms = nullptr;
    std::string dir, tag;
    int W = 0, H = 0, cy = 1, BX = 0, BY = 0;
    size_t fbytes = 0;
    bool synth = false;
    std::vector<int> vb, vf;
    int nf_vec = 0;
  };

  bool read_at(const std::string &path, size_t off, void *dst, size_t n)
  {
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f)
      return false;
#ifdef _WIN32
    const int sk = _fseeki64(f, (long long)off, SEEK_SET);
#else
    const int sk = fseeko(f, (off_t)off, SEEK_SET);
#endif
    const bool ok = !sk && std::fread(dst, 1, n, f) == n;
    std::fclose(f);
    return ok;
  }

  // a deterministic picture with gradients, edges and noise (synthetic frame n)
  void synth_frame(const Ctx &c, int n, std::vector<uint8_t> &fr)
  {
    fr.resize(c.fbytes);
    uint32_t s = 12345u + 7919u * (uint32_t)n;
    for (size_t i = 0; i < fr.size(); i++)
    {
      s = s * 1664525u + 1013904223u;
      fr[i] = (uint8_t)(((i * 31u) >> 3) + (s >> 24) + 17u * n);
    }
  }

  bool get_frame(const Ctx &c, const std::string &name, int n, std::vector<uint8_t> &fr)
  {
    fr.resize(c.fbytes);
    if (c.synth && name == "nn.yuv")
    {
      synth_frame(c, n, fr);
      return true;
    }
    return read_at(c.dir + "\\" + name, (size_t)n * c.fbytes, fr.data(), c.fbytes);
  }

  size_t vec_ints(const Ctx &c) { return (size_t)c.BX * c.BY * 3; }

  bool usable(const Ctx &c, const int *v)
  {
    if (!v)
      return false;
    int bad = 0;
    for (size_t i = 0; i < (size_t)c.BX * c.BY; i++)
      bad += v[3 * i + 2] > 720;
    return bad <= 98 * c.BX * c.BY / 256;
  }

  MvCudaFdiParams params(const Ctx &c, int n, const int *vb, const int *vf, int dbg)
  {
    MvCudaFdiParams p = {};
    p.w = c.W;
    p.h = c.H;
    p.cy = c.cy;
    p.par = n % 2;
    p.use_b = usable(c, vb);
    p.use_f = usable(c, vf);
    p.dbg = dbg;
    return p;
  }

  int run_pass(const Ctx &c, int pass, int n, const std::vector<uint8_t> *fr[4], int dbg, std::vector<uint8_t> &out,
    int iters = 0, double *ms = nullptr)
  {
    const int *vb = c.vb.empty() ? nullptr : c.vb.data() + (size_t)n * vec_ints(c);
    const int *vf = c.vf.empty() ? nullptr : c.vf.data() + (size_t)n * vec_ints(c);
    const MvCudaFdiParams p = params(c, n, vb, vf, dbg);
    const void *fp[4];
    for (int i = 0; i < 4; i++)
      fp[i] = fr[i] ? fr[i]->data() : nullptr;
    out.resize(c.fbytes);
    return c.pass(&p, pass, fp, vb, vf, out.data(), iters, ms);
  }

  bool write_all(const std::string &path, const std::vector<uint8_t> &d)
  {
    FILE *f = std::fopen(path.c_str(), "wb");
    if (!f)
      return false;
    const bool ok = std::fwrite(d.data(), 1, d.size(), f) == d.size();
    std::fclose(f);
    return ok;
  }

  int do_check(Ctx &c, int first, int count, const std::string &od, bool copy_only)
  {
    struct Stage { const char *name; int pass, dbg; };
    const Stage p1[] = { { "deg1", 1, 1 }, { "b1", 1, 2 }, { "l1", 1, 3 }, { "rs", 1, 4 }, { "sl1", 1, 0 }, { "copy", 1, 9 } };
    std::vector<std::vector<uint8_t>> acc; // per stage output files
    const char *names[] = { "deg1", "b1", "l1", "rs", "sl1", "stb", "out", "outc", "copy" };
    std::vector<uint8_t> files[9];
    for (int k = 0; k < count; k++)
    {
      const int n = first + k;
      std::vector<uint8_t> e[3], out;
      for (int i = 0; i < 3; i++)
        if (!get_frame(c, "nn.yuv", n - 1 + i, e[i]))
        {
          std::printf("cannot read frame %d of nn.yuv\n", n - 1 + i);
          return 2;
        }
      const std::vector<uint8_t> *fr[4] = { &e[0], &e[1], &e[2], nullptr };
      for (const Stage &s : p1)
      {
        if (copy_only && s.dbg != 9)
          continue;
        const int rc = run_pass(c, s.pass, n, fr, s.dbg, out);
        if (rc)
        {
          std::printf("stage %s frame %d: rc %d\n", s.name, n, rc);
          return 3;
        }
        const int idx = (int)(std::find_if(std::begin(names), std::end(names), [&](const char *x) { return !std::strcmp(x, s.name); }) - names);
        files[idx].insert(files[idx].end(), out.begin(), out.end());
      }
      if (copy_only)
        continue;
      // pass 2 with the reference C frames
      std::vector<uint8_t> cc[3];
      for (int i = 0; i < 3; i++)
        if (!read_at(c.dir + "\\fq_" + c.tag + "_L2_sl1.yuv", (size_t)(n - 1 + i - T0) * c.fbytes, (cc[i].resize(c.fbytes), cc[i].data()), c.fbytes))
        {
          std::printf("cannot read C frame %d\n", n - 1 + i);
          return 2;
        }
      const std::vector<uint8_t> *f2[4] = { &cc[0], &cc[1], &cc[2], &e[1] };
      for (int dbg : { 5, 0 })
      {
        const int rc = run_pass(c, 2, n, f2, dbg, out);
        if (rc)
        {
          std::printf("pass 2 dbg %d frame %d: rc %d\n", dbg, n, rc);
          return 3;
        }
        auto &fl = files[dbg == 5 ? 5 : 6];
        fl.insert(fl.end(), out.begin(), out.end());
      }
      // pass 2 with our own pass 1 output
      std::vector<uint8_t> own[3];
      for (int i = 0; i < 3; i++)
      {
        std::vector<uint8_t> ee[3];
        for (int j = 0; j < 3; j++)
          if (!get_frame(c, "nn.yuv", n - 2 + i + j, ee[j]))
            return 2;
        const std::vector<uint8_t> *f1[4] = { &ee[0], &ee[1], &ee[2], nullptr };
        if (run_pass(c, 1, n - 1 + i, f1, 0, own[i]))
          return 3;
      }
      const std::vector<uint8_t> *f3[4] = { &own[0], &own[1], &own[2], &e[1] };
      if (run_pass(c, 2, n, f3, 0, out))
        return 3;
      files[7].insert(files[7].end(), out.begin(), out.end());
    }
    for (int i = 0; i < 9; i++)
      if (!files[i].empty() && !write_all(od + "\\s3_" + names[i] + ".yuv", files[i]))
      {
        std::printf("cannot write %s\n", names[i]);
        return 4;
      }
    std::printf("check done: %d frames from n = %d%s\n", count, first, c.synth ? " (synthetic input)" : "");
    return 0;
  }

  int do_time(Ctx &c, int n, int iters, int repeats)
  {
    std::vector<uint8_t> e[3], out;
    for (int i = 0; i < 3; i++)
      if (!get_frame(c, "nn.yuv", n - 1 + i, e[i]))
        return 2;
    const std::vector<uint8_t> *f1[4] = { &e[0], &e[1], &e[2], nullptr };
    const std::vector<uint8_t> *f2[4] = { &e[0], &e[1], &e[2], &e[1] };
    double med[2] = {};
    std::vector<double> hv;
    for (int pass = 1; pass <= 2; pass++)
    {
      std::vector<double> v;
      for (int r = 0; r < repeats; r++)
      {
        double ms = 0;
        const int rc = run_pass(c, pass, n, pass == 1 ? f1 : f2, 0, out, iters, &ms);
        if (rc)
          return 3;
        v.push_back(ms);
        std::printf("pass %d repeat %d: %.4f ms per dispatch\n", pass, r, ms);
        if (c.hp_ms)
        {
          hv.push_back(c.hp_ms());
          std::printf("prepass (half-sample planes, per frame) repeat %d: %.4f ms\n", r, hv.back());
        }
      }
      std::sort(v.begin(), v.end());
      med[pass - 1] = v[v.size() / 2];
      std::printf("pass %d median %.4f ms\n", pass, med[pass - 1]);
    }
    std::printf("sum of the medians %.4f ms\n", med[0] + med[1]);
    if (!hv.empty())
    {
      std::sort(hv.begin(), hv.end());
      const double h = hv[hv.size() / 2];
      std::printf("prepass median %.4f ms per frame; sum with 2 prepasses (one per pass) %.4f ms\n", h, med[0] + med[1] + 2 * h);
    }
    return 0;
  }
}

namespace
{
  // search side: the 7 frames n-3 .. n+3 (indices clamped into the clip), one debug stage per call
  // vector outputs of the search side
  struct SearchVec
  {
    std::vector<int> bq, fq, vb, vf;
    int cnt[2] = { 0, 0 };
  };

  int search_call(const Ctx &c, int n, int nframes, int dbg, std::vector<uint8_t> &out, size_t out_bytes, int iters = 0,
    double *ms = nullptr, const int *tb = nullptr, SearchVec *sv = nullptr)
  {
    std::vector<uint8_t> fr[7];
    const void *fp[7];
    for (int i = 0; i < 7; i++)
    {
      const int m = std::min(std::max(n - 3 + i, 0), nframes - 1);
      if (!get_frame(c, "nn.yuv", m, fr[i]))
      {
        std::printf("cannot read frame %d of nn.yuv\n", m);
        return 2;
      }
      fp[i] = fr[i].data();
    }
    MvCudaFdiParams p = {};
    p.w = c.W;
    p.h = c.H;
    p.cy = c.cy;
    p.dbg = dbg;
    out.assign(out_bytes, 0);
    if (sv)
    {
      const size_t nb = (size_t)c.BX * c.BY;
      sv->bq.assign(nb * 2, 0);
      sv->fq.assign(nb * 2, 0);
      sv->vb.assign(nb * 3, 0);
      sv->vf.assign(nb * 3, 0);
    }
    return c.search(&p, fp, tb, sv ? sv->bq.data() : nullptr, sv ? sv->fq.data() : nullptr, sv ? sv->vb.data() : nullptr,
      sv ? sv->vf.data() : nullptr, sv ? sv->cnt : nullptr, out.data(), iters, ms);
  }

  int nframes_of(const Ctx &c)
  {
    FILE *f = std::fopen((c.dir + "\\nn.yuv").c_str(), "rb");
    if (!f)
      return 64; // synthetic input
    std::fseek(f, 0, SEEK_END);
    const long long sz = std::ftell(f);
    std::fclose(f);
    return (int)(sz / (long long)c.fbytes);
  }

  int do_scheck(Ctx &c, int first, int count, const std::string &od, const std::string &dbgs)
  {
    if (!c.search)
    {
      std::printf("the library has no search-side entry\n");
      return 1;
    }
    const int nf = nframes_of(c);
    std::vector<int> list;
    for (size_t i = 0; i < dbgs.size(); i++)
      if (dbgs[i] >= '0' && dbgs[i] <= '9')
        list.push_back(dbgs[i] - '0');
    int pw = c.W, ph = c.H;
    size_t pyr_n = 0;
    for (int l = 1; l <= 4; l++)
    {
      pw /= 2;
      ph /= 2;
      pyr_n += (size_t)pw * ph;
    }
    std::vector<uint8_t> s16, pyr, sr;
    for (int k = 0; k < count; k++)
    {
      const int n = first + k;
      std::vector<uint8_t> o;
      for (int dbg : list)
      {
        const size_t sz = dbg == 1 ? (size_t)c.W * c.H * 2 : dbg == 2 ? pyr_n * 2 : (size_t)c.W * c.H;
        if (dbg >= 3 && dbg <= 5)
          continue;
        const int rc = search_call(c, n, nf, dbg, o, sz);
        if (rc)
        {
          std::printf("search stage %d frame %d: rc %d\n", dbg, n, rc);
          return 3;
        }
        std::vector<uint8_t> &dst = dbg == 1 ? s16 : dbg == 2 ? pyr : sr;
        dst.insert(dst.end(), o.begin(), o.end());
      }
      FILE *rf = std::fopen((c.dir + "\\fq_" + c.tag + "_dbgsr_" + std::to_string(n) + ".u8").c_str(), "rb");
      if (rf)
      {
        std::fclose(rf);
        std::vector<uint8_t> all;
        bool any = false;
        for (int dbg = 3; dbg <= 5; dbg++)
          if (std::find(list.begin(), list.end(), dbg) != list.end())
          {
            const int rc = search_call(c, n, nf, dbg, o, (size_t)c.W * c.H);
            if (rc)
            {
              std::printf("search stage %d frame %d: rc %d\n", dbg, n, rc);
              return 3;
            }
            all.insert(all.end(), o.begin(), o.end());
            any = true;
          }
        if (any && !write_all(od + "\\s3s_dbgsr_" + std::to_string(n) + ".u8", all))
          return 4;
      }
    }
    if ((!s16.empty() && !write_all(od + "\\s3s_s16.u16", s16)) || (!pyr.empty() && !write_all(od + "\\s3s_pyr.u16", pyr)) ||
      (!sr.empty() && !write_all(od + "\\s3s_sr.u8", sr)))
    {
      std::printf("cannot write the outputs\n");
      return 4;
    }
    std::printf("scheck done: %d frames from n = %d\n", count, first);
    return 0;
  }

  // backward vectors of frame n of the reference dump (int32 (BY, BX, 2)); false when there is no dump
  bool ref_bq(const Ctx &c, int n, std::vector<int> &v)
  {
    v.assign((size_t)c.BX * c.BY * 2, 0);
    if (n < 0)
      return true;
    return read_at(c.dir + "\\fq_" + c.tag + "_bq.i32", (size_t)n * v.size() * 4, v.data(), v.size() * 4);
  }

  // chain: closed-loop search from frame 0 (vectors and counts stay in host memory), then the output passes of the
  // frames first .. first + count - 1 with the searched vectors and the use flags derived from the counts
  int do_chain(Ctx &c, int first, int count, const std::string &od)
  {
    if (!c.search)
    {
      std::printf("the library has no search-side entry\n");
      return 1;
    }
    const int nf = nframes_of(c);
    const int last = first + count; // vectors of frame n + 1 are needed
    if (first < 2 || last > nf - 2)
    {
      std::printf("chain: frames first - 1 .. last + 1 must lie in 1 .. %d\n", nf - 2);
      return 1;
    }
    const size_t nb = (size_t)c.BX * c.BY;
    std::vector<std::vector<int>> vbs(last + 1), vfs(last + 1);
    std::vector<int> ub(last + 1, 0), uf(last + 1, 0);
    std::vector<int> prev(nb * 2, 0);
    for (int n = 0; n <= last; n++)
    {
      std::vector<uint8_t> o;
      SearchVec sv;
      const int rc = search_call(c, n, nf, 0, o, 0, 0, nullptr, prev.data(), &sv);
      if (rc)
      {
        std::printf("search frame %d: rc %d\n", n, rc);
        return 3;
      }
      prev = sv.bq;
      vbs[n] = sv.vb;
      vfs[n] = sv.vf;
      const int lim = (int)(98 * nb / 256);
      ub[n] = sv.cnt[0] <= lim;
      uf[n] = sv.cnt[1] <= lim;
    }
    auto pass_at = [&](int pass, int m, const std::vector<uint8_t> *fr[4], std::vector<uint8_t> &out) {
      MvCudaFdiParams p = {};
      p.w = c.W;
      p.h = c.H;
      p.cy = c.cy;
      p.par = m % 2;
      p.use_b = ub[m];
      p.use_f = uf[m];
      const void *fp[4];
      for (int i = 0; i < 4; i++)
        fp[i] = fr[i] ? fr[i]->data() : nullptr;
      out.resize(c.fbytes);
      return c.pass(&p, pass, fp, vbs[m].data(), vfs[m].data(), out.data(), 0, nullptr);
    };
    std::vector<std::vector<uint8_t>> p1(last + 2);
    auto get_p1 = [&](int m) -> int {
      if (!p1[m].empty())
        return 0;
      std::vector<uint8_t> ee[3];
      for (int j = 0; j < 3; j++)
        if (!get_frame(c, "nn.yuv", m - 1 + j, ee[j]))
          return 2;
      const std::vector<uint8_t> *f1[4] = { &ee[0], &ee[1], &ee[2], nullptr };
      return pass_at(1, m, f1, p1[m]) ? 3 : 0;
    };
    std::vector<uint8_t> all, e1, out;
    for (int k = 0; k < count; k++)
    {
      const int n = first + k;
      for (int i = 0; i < 3; i++)
        if (const int rc = get_p1(n - 1 + i))
        {
          std::printf("pass 1 frame %d: rc %d\n", n - 1 + i, rc);
          return rc;
        }
      if (!get_frame(c, "nn.yuv", n, e1))
        return 2;
      const std::vector<uint8_t> *f3[4] = { &p1[n - 1], &p1[n], &p1[n + 1], &e1 };
      if (pass_at(2, n, f3, out))
      {
        std::printf("pass 2 frame %d failed\n", n);
        return 3;
      }
      all.insert(all.end(), out.begin(), out.end());
      std::vector<uint8_t>().swap(p1[n - 1]);
    }
    if (!write_all(od + "\\s3s_out.yuv", all))
      return 4;
    std::printf("chain done: %d frames from n = %d\n", count, first);
    return 0;
  }

  int do_stime(Ctx &c, int n, int iters, int repeats)
  {
    const int nf = nframes_of(c);
    std::vector<double> v;
    std::vector<uint8_t> o;
    std::vector<int> tb;
    const bool have_tb = ref_bq(c, n - 1, tb);
    for (int r = 0; r < repeats; r++)
    {
      double ms = 0;
      const int rc = search_call(c, n, nf, 0, o, 0, iters, &ms, have_tb ? tb.data() : nullptr);
      if (rc)
        return 3;
      v.push_back(ms);
      std::printf("repeat %d: %.4f ms per production set\n", r, ms);
      if (c.stage_ms)
        std::printf("  stages alone (ms): sc %.4f proj %.4f fs %.4f l4 %.4f it %.4f sad %.4f\n", c.stage_ms(0), c.stage_ms(1),
          c.stage_ms(2), c.stage_ms(3), c.stage_ms(4), c.stage_ms(5));
      if (c.stage_ms && c.stage_ms(12) >= 0)
        std::printf("  level iterations alone (ms): L3 %.4f %.4f L2 %.4f %.4f L1 %.4f %.4f L0 %.4f\n", c.stage_ms(6), c.stage_ms(7),
          c.stage_ms(8), c.stage_ms(9), c.stage_ms(10), c.stage_ms(11), c.stage_ms(12));
    }
    std::sort(v.begin(), v.end());
    std::printf("median %.4f ms per production set\n", v[v.size() / 2]);
    return 0;
  }

  // element count of the level blob (debug stage 7)
  size_t blob_ints(const Ctx &c)
  {
    size_t tot = 0;
    for (int d = 0; d < 2; d++)
    {
      tot += (d ? (size_t)c.BX * c.BY * 2 : 0) + 2;
      for (int L = 4; L >= 0; L--)
      {
        const int t = L >= 2 ? 1 << L : 1, o = L >= 2 ? t / 2 - 1 : 0;
        const size_t ny = (c.BY - 1 - o) / t + 1, nx = (c.BX - 1 - o) / t + 1;
        tot += ny * nx * 2 * (L == 4 ? 3 : L == 0 ? 1 : 2);
      }
    }
    return tot;
  }

  int do_vcheck(Ctx &c, int first, int count, const std::string &od, const std::string &kind)
  {
    if (!c.search)
    {
      std::printf("the library has no search-side entry\n");
      return 1;
    }
    const bool closed = kind == "closed";
    if (!closed && kind != "open")
    {
      std::printf("vcheck: open or closed\n");
      return 1;
    }
    if (closed && first != 0)
    {
      std::printf("vcheck closed starts at frame 0\n");
      return 1;
    }
    const int nf = nframes_of(c);
    int blobs = 0;
    std::vector<int> abq, afq, avb, avf, prev((size_t)c.BX * c.BY * 2, 0);
    std::string cntt;
    for (int k = 0; k < count; k++)
    {
      const int n = first + k;
      std::vector<int> tb;
      if (closed)
        tb = prev;
      else if (!ref_bq(c, n - 1, tb))
      {
        std::printf("cannot read the reference vectors of frame %d\n", n - 1);
        return 2;
      }
      bool blob = false;
      if (FILE *rf = std::fopen((c.dir + "\\fq_" + c.tag + "_lv_" + std::to_string(n) + ".i32").c_str(), "rb"))
      {
        std::fclose(rf);
        blob = true;
      }
      std::vector<uint8_t> o;
      SearchVec sv;
      int rc = search_call(c, n, nf, blob ? 7 : 0, o, blob ? blob_ints(c) * 4 : 0, 0, nullptr, tb.data(), &sv);
      if (rc)
      {
        std::printf("search frame %d: rc %d\n", n, rc);
        return 3;
      }
      if (blob && !write_all(od + "\\s3s_lv_" + std::to_string(n) + ".i32", o))
        return 4;
      blobs += blob;
      prev = sv.bq;
      if (closed && n == 0)
        continue; // frame 0 only feeds the temporal input; the outputs start at frame 1 (as the open runs)
      abq.insert(abq.end(), sv.bq.begin(), sv.bq.end());
      afq.insert(afq.end(), sv.fq.begin(), sv.fq.end());
      avb.insert(avb.end(), sv.vb.begin(), sv.vb.end());
      avf.insert(avf.end(), sv.vf.begin(), sv.vf.end());
      cntt += std::to_string(n) + " " + std::to_string(sv.cnt[0]) + " " + std::to_string(sv.cnt[1]) + "\n";
    }
    auto wi = [&](const char *nm, const std::vector<int> &v) {
      return write_all(od + "\\" + nm, std::vector<uint8_t>((const uint8_t *)v.data(), (const uint8_t *)(v.data() + v.size())));
    };
    if (!wi("s3s_bq.i32", abq) || !wi("s3s_fq.i32", afq) || !wi("s3s_vb.i32", avb) || !wi("s3s_vf.i32", avf) ||
      !write_all(od + "\\s3s_cnt.txt", std::vector<uint8_t>(cntt.begin(), cntt.end())))
      return 4;
    std::printf("vcheck %s done: %d frames, %d level blobs\n", kind.c_str(), count, blobs);
    return 0;
  }

  // The motion search of QTGMC Slow (pNum 3) as the public parallel-search entry runs it: MSuper pel 2, sharp 2,
  // hpad = vpad = 8, luma only; blocks 16x16 overlap 8, all levels, hexagon search (searchparam 2, pelsearch 2,
  // search_coarse 3), lambda 400, lsad 400, pnew = pzero 25, global, plevel 0, badSAD 10000, badrange 24, meander.
  struct GSearch
  {
    decltype(&mvcuda_frame_upload) upload = nullptr;
    decltype(&mvcuda_gnsearch2_token) search2 = nullptr;
    MvCudaSuperParams sp = {};
    MvCudaGnParams gp = {};
    int words = 0; // payload words of one frame (MAnalyse layout)
  };

  bool gsearch_init(const Ctx &c, void *lib, GSearch &g)
  {
    g.upload = reinterpret_cast<decltype(g.upload)>(dynlib::symbol(lib, "mvcuda_frame_upload"));
    g.search2 = reinterpret_cast<decltype(g.search2)>(dynlib::symbol(lib, "mvcuda_gnsearch2_token"));
    if (!g.upload || !g.search2)
      return false;
    const int bs = 16, ov = 8;
    // levels as MAnalyse with levels 0: down to one block; MSuper of the same frame size has at least as many
    const int wb = (bs - ov) * c.BX + ov, hb = (bs - ov) * c.BY + ov;
    int levels = 0;
    g.words = 2;
    while (((wb >> levels) - ov) / (bs - ov) > 0 && ((hb >> levels) - ov) / (bs - ov) > 0)
    {
      g.words += 1 + 3 * (((wb >> levels) - ov) / (bs - ov)) * (((hb >> levels) - ov) / (bs - ov));
      levels++;
    }
    MvCudaSuperParams &sp = g.sp;
    sp.width = c.W;
    sp.height = c.H;
    sp.x_ratio_uv = 2; // the luma level sizes of MSuper depend on the chroma ratios, also without chroma
    sp.y_ratio_uv = c.cy;
    sp.hpad = 8;
    sp.vpad = 8;
    sp.pel = 2;
    sp.levels = levels;
    sp.bits_per_pixel = 8;
    sp.chroma = 0;
    sp.rfilter = 2;
    sp.sharp = 2;
    MvCudaGnParams &gp = g.gp;
    gp.blk_x = gp.blk_y = bs;
    gp.overlap_x = gp.overlap_y = ov;
    gp.n_blk_x = c.BX;
    gp.n_blk_y = c.BY;
    gp.n_levels = levels;
    gp.lambda = 100 * bs * bs / 64;
    gp.lsad = 400 * bs * bs / 64;
    gp.pnew = 25;
    gp.pzero = 25;
    gp.pglobal = 0;
    gp.plevel = 0;
    gp.use_global = 1;
    gp.search = 4;
    gp.pel_search = 2;
    gp.search_coarse = 3;
    gp.search_param = 2;
    gp.bad_sad = 10000 * bs * bs / 64;
    gp.bad_range = 24;
    gp.meander = 1;
    return true;
  }

  // gcheck: the search on every frame pair (n, n + 1) of a search clip file: one pair call gives the backward vectors
  // of n (n against n + 1) and the forward vectors of n + 1 (n + 1 against n). Writes <out dir>\g1_b.bin / g1_f.bin as
  // the vector clips of MAnalyse (isb true / false, delta 1): per frame a 256-byte header (zeros here) and the payload;
  // frames without a partner (b: the last one, f: the first one) are all zero.
  int do_gcheck(Ctx &c, void *lib, const std::string &file, int first, int count, const std::string &od)
  {
    GSearch g;
    if (!gsearch_init(c, lib, g))
    {
      std::printf("the library has no parallel-search entry\n");
      return 1;
    }
    // .u8: Y planes only, else 8-bit planar frames of the clip's format
    const bool yonly = file.size() > 3 && file.compare(file.size() - 3, 3, ".u8") == 0;
    const size_t fsz = yonly ? (size_t)c.W * c.H : c.fbytes;
    const size_t fb = 256 + (size_t)g.words * 4;
    std::vector<uint8_t> outb(fb * count, 0), outf(fb * count, 0);
    std::vector<uint8_t> fa(fsz), fbuf(fsz);
    MvCudaFrameFormat fmt = {};
    fmt.width = c.W;
    fmt.height = c.H;
    fmt.planes = 1;
    fmt.bytes_per_sample = 1;
    fmt.bits_per_sample = 8;
    fmt.x_ratio_uv = fmt.y_ratio_uv = 1;
    auto up = [&](const std::vector<uint8_t> &fr, unsigned long long &tk) {
      const void *src[3] = { fr.data(), nullptr, nullptr };
      const int pitch[3] = { c.W, 0, 0 };
      MvCudaTokenHeader h = {};
      const int rc = g.upload(&fmt, src, pitch, 0, 0, &h);
      tk = h.token;
      return rc;
    };
    if (!read_at(file, (size_t)first * fsz, fa.data(), fsz))
    {
      std::printf("cannot read frame %d of %s\n", first, file.c_str());
      return 2;
    }
    unsigned long long ta = 0, tb = 0;
    if (up(fa, ta))
      return 3;
    int pairs = 0;
    for (int k = 0; k + 1 < count; k++)
    {
      if (!read_at(file, (size_t)(first + k + 1) * fsz, fbuf.data(), fsz))
      {
        std::printf("cannot read frame %d of %s\n", first + k + 1, file.c_str());
        return 2;
      }
      if (up(fbuf, tb))
        return 3;
      int *pb = (int *)(outb.data() + fb * k + 256);
      int *pf = (int *)(outf.data() + fb * (k + 1) + 256);
      int rc = g.search2(&g.sp, &g.gp, ta, tb, pb, pf, g.words);
      if (rc == MVCUDA_TOKEN_GONE)
      {
        // evicted: upload both again (their super frames are made again on first use)
        if (up(fa, ta) || up(fbuf, tb))
          return 3;
        rc = g.search2(&g.sp, &g.gp, ta, tb, pb, pf, g.words);
      }
      if (rc || pb[0] != g.words || pf[0] != g.words)
      {
        std::printf("pair %d/%d: rc %d, words %d %d (expected %d)\n", first + k, first + k + 1, rc, pb[0], pf[0], g.words);
        return 3;
      }
      fa.swap(fbuf);
      ta = tb;
      pairs++;
    }
    if (!write_all(od + "\\g1_b.bin", outb) || !write_all(od + "\\g1_f.bin", outf))
      return 4;
    std::printf("gcheck done: %d pairs, %d levels, %d words per frame\n", pairs, g.sp.levels, g.words);
    return 0;
  }

  // QTGMC Slow's search clip (TR0 2, Rep0 4, SrchClipPP 3, no chroma motion) on the device, luma only, through the
  // library's token entries: Bob(0, 0.5) of every field, TemporalSoften 1 / 2 (scenechange 28) merged 0.357 / 0.125,
  // KeepOnlyBobShimmerFixes 4, RemoveGrain 12, GaussResize p=2 over w + epsilon, MergeLuma 0.1, then the two lutxy
  // limits. The resampling programs are AviSynth's, made on the host.
  struct QSrch
  {
    decltype(&mvcuda_frame_upload) upload = nullptr;
    decltype(&mvcuda_frame_download) download = nullptr;
    decltype(&mvcuda_resample_program_create) prog_create = nullptr;
    decltype(&mvcuda_resample_v) resample_v = nullptr;
    decltype(&mvcuda_resample_2d) resample_2d = nullptr;
    decltype(&mvcuda_temporal_binomial) binomial = nullptr;
    decltype(&mvcuda_lut2_create) lut_create = nullptr;
    decltype(&mvcuda_kobs) kobs = nullptr;
    decltype(&mvcuda_removegrain) removegrain = nullptr;
    decltype(&mvcuda_merge) merge = nullptr;
    decltype(&mvcuda_mt) mt = nullptr;
    MvCudaFrameFormat fmt = {}; // Y only, W x H
    unsigned long long bob[2][3] = {}, gh[3] = {}, gv[3] = {}; // bob[1]: top fields
    int g_h_first = 0;
    unsigned long long lut_k1 = 0, lut_k2 = 0, lut_tw = 0, lut_fin = 0;
    int sc = 0, w1 = 0, inv1 = 0, w2 = 0, inv2 = 0, tail = 0, wm = 0, invm = 0;
  };

  unsigned long long qs_program(const QSrch &q, const cf::ResampleKernel &k, int src, double start, double size, int dst)
  {
    const cf::ResampleProgram p = cf::make_program(k, src, start, size, dst, 8, 0.5, 0.5);
    return q.prog_create(p.target_size, p.taps, p.offset.data(), p.coeff.data());
  }

  bool qsrch_init(const Ctx &c, void *lib, QSrch &q)
  {
    auto sym = [&](auto &fn, const char *name) {
      fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dynlib::symbol(lib, name));
      return fn != nullptr;
    };
    if (!sym(q.upload, "mvcuda_frame_upload") || !sym(q.download, "mvcuda_frame_download") ||
      !sym(q.prog_create, "mvcuda_resample_program_create") || !sym(q.resample_v, "mvcuda_resample_v") ||
      !sym(q.resample_2d, "mvcuda_resample_2d") || !sym(q.binomial, "mvcuda_temporal_binomial") ||
      !sym(q.lut_create, "mvcuda_lut2_create") || !sym(q.kobs, "mvcuda_kobs") || !sym(q.removegrain, "mvcuda_removegrain") ||
      !sym(q.merge, "mvcuda_merge") || !sym(q.mt, "mvcuda_mt"))
      return false;
    q.fmt.width = c.W;
    q.fmt.height = c.H;
    q.fmt.planes = 1;
    q.fmt.bytes_per_sample = 1;
    q.fmt.bits_per_sample = 8;
    q.fmt.x_ratio_uv = q.fmt.y_ratio_uv = 1;
    // Bob: FilteredResizeV of each field, subrange_top +0.25 (top) / -0.25 (bottom)
    const cf::MitchellNetravaliKernel bic(0.0, 0.5);
    const int fh = c.H / 2;
    for (int t = 0; t < 2; t++)
      if (!(q.bob[t][0] = qs_program(q, bic, fh, t ? 0.25 : -0.25, (double)fh, c.H)))
        return false;
    // GaussResize(w, h, 0, 0, w + epsilon, h + epsilon, p=2): epsilon 0.0001 of the script (a double in the script
    // language; QSC_EPS_FLOAT=1 rounds the window to float instead)
    const bool epsf = std::getenv("QSC_EPS_FLOAT") && std::atoi(std::getenv("QSC_EPS_FLOAT"));
    const double sw = epsf ? (double)(float)(c.W + 0.0001) : c.W + 0.0001, sh = epsf ? (double)(float)(c.H + 0.0001) : c.H + 0.0001;
    const cf::GaussianKernel gauss(2.0, 2.0, 4.0);
    q.g_h_first = !(sh * c.W < sw * c.H) ? 1 : 0;
    if (!(q.gh[0] = qs_program(q, gauss, c.W, 0.0, sw, c.W)) || !(q.gv[0] = qs_program(q, gauss, c.H, 0.0, sh, c.H)))
      return false;
    // lutxy tables, index x * 256 + y
    std::vector<unsigned char> k1(65536), k2(65536), tw(65536), fin(65536);
    const int rnd = std::getenv("QSC_RND") ? std::atoi(std::getenv("QSC_RND")) : 0;
    for (int x = 0; x < 256; x++)
      for (int y = 0; y < 256; y++)
      {
        const int i = x * 256 + y;
        k1[i] = (unsigned char)(x < 129 ? x : (y < 128 ? 128 : y));
        k2[i] = (unsigned char)(x > 127 ? x : (y > 128 ? 128 : y));
        tw[i] = (unsigned char)(x + 3 < y ? x + 3 : x - 3 > y ? x - 3 : y);
        int v;
        if (x + 7 < y)
          v = x + 2;
        else if (x - 7 > y)
          v = x - 2;
        else
        {
          const float f = (float)(x * 51 + y * 49) / 100.0f;
          v = rnd == 1 ? (int)f : rnd == 2 ? (int)std::nearbyint(f) : (int)(f + 0.5f);
        }
        fin[i] = (unsigned char)std::clamp(v, 0, 255);
      }
    if (!(q.lut_k1 = q.lut_create(k1.data())) || !(q.lut_k2 = q.lut_create(k2.data())) || !(q.lut_tw = q.lut_create(tw.data())) ||
      !(q.lut_fin = q.lut_create(fin.data())))
      return false;
    // TemporalSoften's scene change threshold as its constructor scales it; Merge weights of the weighted mode
    q.sc = 28 * ((c.W / 32) * 32) * c.H;
    q.w1 = (int)(0.357f * 32767.0f + 0.5f);
    q.inv1 = 32767 - q.w1;
    q.w2 = (int)(0.125f * 32767.0f + 0.5f);
    q.inv2 = 32767 - q.w2;
    q.wm = (int)(0.1f * 32767.0f + 0.5f);
    q.invm = 32767 - q.wm;
    q.tail = c.W / 16 * 16;
    return true;
  }

  // The field bob frame n (top field first) of the source token of frame n / 2
  int qs_bob(const QSrch &q, unsigned long long src, int n, unsigned long long &out)
  {
    const bool top = (n & 1) == 0;
    const int r = top ? 0 : 1;
    const int rs[3] = { r, r, r }, st[3] = { 2, 2, 2 };
    MvCudaTokenHeader h = {};
    const int rc = q.resample_v(q.bob[top ? 1 : 0], src, rs, st, &q.fmt, 0, n, &h);
    out = h.token;
    return rc;
  }

  // The search clip frame from the bob frames b[0 .. 4] = n - 2 .. n + 2 (clamped to the clip)
  int qs_frame(const QSrch &q, const unsigned long long b[5], int n, unsigned long long &out)
  {
    MvCudaTokenHeader h = {};
    int rc = q.binomial(b, 255, 0, q.sc, q.w1, q.inv1, q.w2, q.inv2, q.tail, 0, 0, 0, n, &h);
    if (rc)
      return 10 + rc;
    const unsigned long long bin = h.token;
    if ((rc = q.kobs(bin, b[2], 4, 1, q.lut_k1, q.lut_k2, 0, n, &h)))
      return 20 + rc;
    const unsigned long long r0 = h.token;
    const int rgm[3] = { 12, -1, -1 };
    if ((rc = q.removegrain(r0, rgm, 0, n, &h)))
      return 30 + rc;
    const unsigned long long rg = h.token;
    if ((rc = q.resample_2d(q.gh, q.gv, q.g_h_first, rg, &q.fmt, 0, n, &h)))
      return 40 + rc;
    const unsigned long long gs = h.token;
    const int mm[3] = { 1, 0, 0 }, tl[3] = { q.tail, 0, 0 };
    if ((rc = q.merge(gs, r0, mm, q.wm, q.invm, tl, 0, n, &h)))
      return 50 + rc;
    const unsigned long long sb = h.token;
    const int op[3] = { MVCUDA_MT_LUT, MVCUDA_MT_COPY_A, MVCUDA_MT_COPY_A };
    if ((rc = q.mt(op, r0, b[2], b[2], q.lut_tw, 0, 0, 0, n, &h)))
      return 60 + rc;
    const unsigned long long tw = h.token;
    if ((rc = q.mt(op, sb, tw, tw, q.lut_fin, 0, 0, 0, n, &h)))
      return 70 + rc;
    out = h.token;
    return 0;
  }

  // qcheck: the search clip of every bob frame of <clip dir>\src.yuv (written to <out dir>\qsc.u8, Y only), then the
  // search on the pairs (n, n + 1), n = first .. first + count - 2, from those device frames as gcheck (g1_b.bin /
  // g1_f.bin). qtime: ms per search-clip frame (bob + chain, wall time of the calls, `reps` passes over 16 frames).
  int do_qcheck(Ctx &c, void *lib, int first, int count, const std::string &od, int reps)
  {
    QSrch q;
    GSearch g;
    if (!qsrch_init(c, lib, q) || !gsearch_init(c, lib, g))
    {
      std::printf("the library lacks an entry of the search-clip chain\n");
      return 1;
    }
    const std::string sp = c.dir + "\\src.yuv";
    FILE *f = std::fopen(sp.c_str(), "rb");
    if (!f)
      return 2;
#ifdef _WIN32
    _fseeki64(f, 0, SEEK_END);
    const long long fsize = _ftelli64(f);
#else
    fseeko(f, 0, SEEK_END);
    const long long fsize = (long long)ftello(f);
#endif
    const int nsrc = (int)(fsize / (long long)c.fbytes);
    std::fclose(f);
    const int nb = 2 * nsrc;
    std::vector<unsigned long long> src(nsrc), bob(nb), sr(nb);
    std::vector<uint8_t> fr((size_t)c.W * c.H);
    for (int k = 0; k < nsrc; k++)
    {
      if (!read_at(sp, (size_t)k * c.fbytes, fr.data(), fr.size()))
        return 2;
      const void *s3[3] = { fr.data(), nullptr, nullptr };
      const int p3[3] = { c.W, 0, 0 };
      MvCudaTokenHeader h = {};
      if (q.upload(&q.fmt, s3, p3, 0, k, &h))
        return 3;
      src[k] = h.token;
    }
    auto build = [&](int n0, int n1) {
      for (int n = std::max(0, n0 - 2); n <= std::min(nb - 1, n1 + 2); n++)
        if (int rc = qs_bob(q, src[n >> 1], n, bob[n]))
          return 100 + rc;
      for (int n = n0; n <= n1; n++)
      {
        unsigned long long b5[5];
        for (int k = 0; k < 5; k++)
          b5[k] = bob[std::clamp(n - 2 + k, 0, nb - 1)];
        if (int rc = qs_frame(q, b5, n, sr[n]))
          return rc;
      }
      return 0;
    };
    if (reps > 0)
    {
      const int n0 = 4, n1 = std::min(nb - 3, n0 + 15);
      std::vector<double> ms;
      for (int r = 0; r < reps; r++)
      {
        const auto t0 = std::chrono::steady_clock::now();
        if (int rc = build(n0, n1))
        {
          std::printf("qtime: chain error %d\n", rc);
          return 3;
        }
        void *d3[3] = { fr.data(), nullptr, nullptr };
        const int p3[3] = { c.W, 0, 0 };
        if (q.download(sr[n1], d3, p3)) // waits for the last frame
          return 3;
        const auto t1 = std::chrono::steady_clock::now();
        ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count() / (n1 - n0 + 1));
      }
      std::vector<double> s = ms;
      std::sort(s.begin(), s.end());
      std::printf("qtime: %d frames x %d reps, ms per search-clip frame: median %.3f min %.3f max %.3f\n", n1 - n0 + 1, reps,
        s[s.size() / 2], s.front(), s.back());
      return 0;
    }
    if (int rc = build(0, nb - 1))
    {
      std::printf("qcheck: chain error %d\n", rc);
      return 3;
    }
    std::vector<uint8_t> all((size_t)c.W * c.H * nb);
    for (int n = 0; n < nb; n++)
    {
      void *d3[3] = { all.data() + (size_t)n * c.W * c.H, nullptr, nullptr };
      const int p3[3] = { c.W, 0, 0 };
      if (int rc = q.download(sr[n], d3, p3))
      {
        std::printf("qcheck: download of %d: %d\n", n, rc);
        return 3;
      }
    }
    if (!write_all(od + "\\qsc.u8", all))
      return 4;
    const size_t fb = 256 + (size_t)g.words * 4;
    std::vector<uint8_t> outb(fb * count, 0), outf(fb * count, 0);
    int pairs = 0;
    for (int k = 0; k + 1 < count && first + k + 1 < nb; k++)
    {
      int *pb = (int *)(outb.data() + fb * k + 256);
      int *pf = (int *)(outf.data() + fb * (k + 1) + 256);
      const int rc = g.search2(&g.sp, &g.gp, sr[first + k], sr[first + k + 1], pb, pf, g.words);
      if (rc || pb[0] != g.words || pf[0] != g.words)
      {
        std::printf("pair %d/%d: rc %d\n", first + k, first + k + 1, rc);
        return 3;
      }
      pairs++;
    }
    if (!write_all(od + "\\g1_b.bin", outb) || !write_all(od + "\\g1_f.bin", outf))
      return 4;
    std::printf("qcheck done: %d search-clip frames, %d pairs\n", nb, pairs);
    return 0;
  }

  // qchain: the whole chain on device frames. Source luma (src.yuv) -> field bob -> QTGMC Slow's search clip -> one pair
  // search per frame pair (n, n + 1) -> the output passes (device-frame entry) on the edi frames (nn.yuv, uploaded once)
  // with the level-0 vectors / SADs of the searches; only the payloads (host, the engine's API) and the output frames
  // leave the device. Production order: per new search-clip frame m the pair (m - 1, m), pass 1 of m - 1, pass 2 of m - 2.
  struct QChain
  {
    const Ctx *c = nullptr;
    QSrch q;
    GSearch g;
    decltype(&mvcuda_fdi_pass_token) pass = nullptr;
    decltype(&mvcuda_fdi_vec_put) vput = nullptr;
    decltype(&mvcuda_fdi_vec_release) vrel = nullptr;
    decltype(&mvcuda_fdi_pass_vtoken) vpass = nullptr;
    bool vsets = true; // vectors of a frame uploaded once for both passes (environment FDI_VSETS=0: per pass)
    std::vector<unsigned long long> vh; // vector set of frame t (0: none)
    std::vector<uint8_t> last_frame; // the last output frame of a timed chain
    MvCudaFrameFormat f3 = {};
    int nsrc = 0, nb = 0;
    std::vector<unsigned long long> src, nn, bob, sr, c1;
    std::vector<std::vector<int>> pb, pf; // payload of the backward search of n / forward search of n
    std::vector<char> have_b, have_f, use_b, use_f; // use flags: computed once per vector set
    size_t l0 = 0; // offset of the level-0 triples in a payload

    const int *vb(int t) const { return have_b[t] ? pb[t].data() + l0 : nullptr; }
    const int *vf(int t) const { return have_f[t] ? pf[t].data() + l0 : nullptr; }

    void reset()
    {
      std::fill(bob.begin(), bob.end(), 0ull);
      std::fill(sr.begin(), sr.end(), 0ull);
      std::fill(c1.begin(), c1.end(), 0ull);
      std::fill(have_b.begin(), have_b.end(), 0);
      std::fill(have_f.begin(), have_f.end(), 0);
      for (auto &h : vh)
        if (h)
        {
          vrel(h);
          h = 0;
        }
    }
    // search-clip frame m (bob frames m - 2 .. m + 2 made when missing)
    int make_sr(int m)
    {
      if (sr[m])
        return 0;
      for (int k = std::max(0, m - 2); k <= std::min(nb - 1, m + 2); k++)
        if (!bob[k])
          if (int rc = qs_bob(q, src[k >> 1], k, bob[k]))
            return 100 + rc;
      unsigned long long b5[5];
      for (int k = 0; k < 5; k++)
        b5[k] = bob[std::clamp(m - 2 + k, 0, nb - 1)];
      return qs_frame(q, b5, m, sr[m]);
    }
    // pair (m, m + 1): backward vectors of m, forward vectors of m + 1
    int pair(int m)
    {
      const int rc = g.search2(&g.sp, &g.gp, sr[m], sr[m + 1], pb[m].data(), pf[m + 1].data(), g.words);
      if (rc || pb[m][0] != g.words || pf[m + 1][0] != g.words)
        return 200 + (rc ? rc : 99);
      have_b[m] = have_f[m + 1] = 1;
      use_b[m] = usable(*c, vb(m));
      use_f[m + 1] = usable(*c, vf(m + 1));
      return 0;
    }
    MvCudaFdiParams prm(int n) const
    {
      MvCudaFdiParams p = {};
      p.w = c->W;
      p.h = c->H;
      p.cy = c->cy;
      p.par = n % 2;
      p.use_b = have_b[n] && use_b[n];
      p.use_f = have_f[n] && use_f[n];
      return p;
    }
    // the vector set of frame n on the device (once)
    int vset(int n)
    {
      if (!vsets || vh[n])
        return 0;
      const MvCudaFdiParams p = prm(n);
      const int rc = vput(&p, vb(n), vf(n), &vh[n]);
      return rc ? 500 + (rc < 0 ? -rc : rc) : 0;
    }
    int run(int which, int n, const unsigned long long fr[4], unsigned long long &out)
    {
      const MvCudaFdiParams p = prm(n);
      MvCudaTokenHeader h = {};
      int rc;
      if (vsets)
      {
        if ((rc = vset(n)) != 0)
          return rc;
        rc = vpass(&p, which, fr, vh[n], 0, n, &h);
        if (which == 2)
        {
          vrel(vh[n]);
          vh[n] = 0;
        }
      }
      else
        rc = pass(&p, which, fr, vb(n), vf(n), 0, n, &h);
      out = h.token;
      return rc ? 300 + 10 * which + (rc < 0 ? -rc : rc) : 0;
    }
    int pass1(int t)
    {
      const unsigned long long fr[4] = { nn[t - 1], nn[t], nn[t + 1], 0 };
      return run(1, t, fr, c1[t]);
    }
    int pass2(int n, unsigned long long &out)
    {
      const unsigned long long fr[4] = { c1[n - 1], c1[n], c1[n + 1], nn[n] };
      return run(2, n, fr, out);
    }
    int download(unsigned long long tk, std::vector<uint8_t> &dst)
    {
      dst.resize(c->fbytes);
      const size_t ys = (size_t)c->W * c->H, cs = (size_t)(c->W / 2) * (c->H / c->cy);
      void *d3[3] = { dst.data(), dst.data() + ys, dst.data() + ys + cs };
      const int p3[3] = { c->W, c->W / 2, c->W / 2 };
      return q.download(tk, d3, p3);
    }
    // production order over the output frames n0 .. n1; each output frame goes to sink (nullptr: kept as a token, only
    // the last one is downloaded to wait for the device)
    int chain(int n0, int n1, const std::function<int(int, unsigned long long)> &sink)
    {
      unsigned long long last = 0;
      for (int m = n0 - 2; m <= n1 + 2; m++)
      {
        if (int rc = make_sr(m))
          return rc;
        if (m == n0 - 2)
          continue;
        if (int rc = pair(m - 1))
          return rc;
        const int t = m - 1; // vectors of t complete (pairs t - 1 / t and t / t + 1) once pair (t, t + 1) is done
        if (t >= n0 - 1 && t <= n1 + 1)
          if (int rc = pass1(t))
            return rc;
        const int n = t - 1;
        if (n >= n0 && n <= n1)
        {
          unsigned long long o = 0;
          if (int rc = pass2(n, o))
            return rc;
          if (sink)
          {
            if (int rc = sink(n, o))
              return rc;
          }
          last = o;
        }
      }
      if (!sink && last)
        return download(last, last_frame);
      return 0;
    }
    // the same work with the search side on its own host threads: one thread makes the search-clip frames, `pt` threads
    // run the pair searches (pair m on thread m % pt, each blocking on its own payload readback) and put the vector sets;
    // the calling thread queues the passes as soon as their vectors exist. Only the last output frame is downloaded.
    int chain_mt(int n0, int n1, int pt)
    {
      const int m0 = n0 - 2, m1 = n1 + 2, cnt = m1 - m0 + 1;
      std::unique_ptr<std::atomic<int>[]> srd(new std::atomic<int>[cnt]), vd(new std::atomic<int>[cnt]);
      for (int i = 0; i < cnt; i++)
      {
        srd[i] = 0;
        vd[i] = 0;
      }
      std::atomic<int> err{ 0 };
      auto wait_flag = [&](std::atomic<int> &f) {
        while (!f.load(std::memory_order_acquire) && !err)
          std::this_thread::yield();
        return !err;
      };
      std::vector<std::thread> th;
      th.emplace_back([&] {
        for (int m = m0; m <= m1 && !err; m++)
        {
          if (int rc = make_sr(m))
            err = rc;
          else
            srd[m - m0].store(1, std::memory_order_release);
        }
      });
      for (int k = 0; k < pt; k++)
        th.emplace_back([&, k] {
          for (int m = m0 + 1 + k; m <= m1 && !err; m += pt)
          {
            if (!wait_flag(srd[m - m0]) || !wait_flag(srd[m - 1 - m0]))
              return;
            int rc = pair(m - 1);
            if (rc)
            {
              err = rc;
              return;
            }
            // the vectors of t = m - 1 are complete once pair (t - 1, t) is done too
            const int t = m - 1;
            if (t >= n0 - 1 && t <= n1 + 1)
            {
              if (t - 1 >= m0 && !wait_flag(vd[t - 1 - m0]))
                return;
              if ((rc = vset(t)) != 0)
              {
                err = rc;
                return;
              }
            }
            vd[t - m0].store(1, std::memory_order_release);
          }
        });
      int rc = 0;
      unsigned long long last = 0;
      for (int t = n0 - 1; t <= n1 + 1 && !rc; t++)
      {
        if (!wait_flag(vd[t - m0]))
          break;
        rc = pass1(t);
        const int n = t - 1;
        if (!rc && n >= n0 && n <= n1)
          rc = pass2(n, last);
      }
      if (rc)
        err = rc;
      for (auto &x : th)
        x.join();
      if (err)
        return err;
      return last ? download(last, last_frame) : 0;
    }
  };

  long long file_size(const std::string &p)
  {
    FILE *f = std::fopen(p.c_str(), "rb");
    if (!f)
      return -1;
#ifdef _WIN32
    _fseeki64(f, 0, SEEK_END);
    const long long s = _ftelli64(f);
#else
    fseeko(f, 0, SEEK_END);
    const long long s = (long long)ftello(f);
#endif
    std::fclose(f);
    return s;
  }

  // qchain <first n> <count> <out dir>: writes <out dir>\qc_out.yuv (frame k = n first + k) and qc_use.txt ("n use_b
  // use_f" per pass-1 frame). qctime <reps>: ms per output frame of the chain over 16 output frames (production order, one
  // wait at the end) and the stages run one after the other over the same frames (each ended by a wait: search clip, pair
  // searches, pass 1, pass 2), median of reps.
  int do_qchain(Ctx &c, void *lib, int first, int count, const std::string &od, int reps)
  {
    QChain z;
    z.c = &c;
    z.pass = reinterpret_cast<decltype(z.pass)>(dynlib::symbol(lib, "mvcuda_fdi_pass_token"));
    z.vput = reinterpret_cast<decltype(z.vput)>(dynlib::symbol(lib, "mvcuda_fdi_vec_put"));
    z.vrel = reinterpret_cast<decltype(z.vrel)>(dynlib::symbol(lib, "mvcuda_fdi_vec_release"));
    z.vpass = reinterpret_cast<decltype(z.vpass)>(dynlib::symbol(lib, "mvcuda_fdi_pass_vtoken"));
    {
      const char *e = std::getenv("FDI_VSETS");
      z.vsets = !(e && e[0] == '0') && z.vput && z.vrel && z.vpass;
    }
    std::printf("vector sets: %s\n", z.vsets ? "once per frame" : "per pass");
    if (!z.pass || !qsrch_init(c, lib, z.q) || !gsearch_init(c, lib, z.g))
    {
      std::printf("the library lacks an entry of the chain\n");
      return 1;
    }
    const std::string sp = c.dir + "\\src.yuv", np = c.dir + "\\nn.yuv";
    z.nsrc = (int)(file_size(sp) / (long long)c.fbytes);
    z.nb = 2 * z.nsrc;
    const int nnn = (int)(file_size(np) / (long long)c.fbytes);
    if (z.nsrc <= 0 || nnn < z.nb)
    {
      std::printf("qchain: src.yuv %d frames, nn.yuv %d frames (needs %d)\n", z.nsrc, nnn, z.nb);
      return 2;
    }
    const int nb = z.nb;
    z.f3.width = c.W;
    z.f3.height = c.H;
    z.f3.planes = 3;
    z.f3.bytes_per_sample = 1;
    z.f3.bits_per_sample = 8;
    z.f3.x_ratio_uv = 2;
    z.f3.y_ratio_uv = c.cy;
    z.src.assign(z.nsrc, 0);
    z.nn.assign(nb, 0);
    z.bob.assign(nb, 0);
    z.sr.assign(nb, 0);
    z.c1.assign(nb, 0);
    z.pb.assign(nb, std::vector<int>(z.g.words));
    z.pf.assign(nb, std::vector<int>(z.g.words));
    z.have_b.assign(nb, 0);
    z.have_f.assign(nb, 0);
    z.use_b.assign(nb, 0);
    z.vh.assign(nb, 0);
    z.use_f.assign(nb, 0);
    z.l0 = (size_t)z.g.words - (size_t)c.BX * c.BY * 3;
    std::vector<uint8_t> fr(c.fbytes);
    const size_t ys = (size_t)c.W * c.H, cs = (size_t)(c.W / 2) * (c.H / c.cy);
    for (int k = 0; k < z.nsrc; k++)
    {
      if (!read_at(sp, (size_t)k * c.fbytes, fr.data(), ys))
        return 2;
      const void *s3[3] = { fr.data(), nullptr, nullptr };
      const int p3[3] = { c.W, 0, 0 };
      MvCudaTokenHeader h = {};
      if (z.q.upload(&z.q.fmt, s3, p3, 0, k, &h))
        return 3;
      z.src[k] = h.token;
    }
    for (int k = 0; k < nb; k++)
    {
      if (!read_at(np, (size_t)k * c.fbytes, fr.data(), c.fbytes))
        return 2;
      const void *s3[3] = { fr.data(), fr.data() + ys, fr.data() + ys + cs };
      const int p3[3] = { c.W, c.W / 2, c.W / 2 };
      MvCudaTokenHeader h = {};
      if (z.q.upload(&z.f3, s3, p3, 0, k, &h))
        return 3;
      z.nn[k] = h.token;
    }
    if (reps <= 0)
    {
      const int last = first + count - 1;
      if (first < 2 || last + 2 > nb - 1)
      {
        std::printf("qchain: output frames must lie in 2 .. %d\n", nb - 3);
        return 1;
      }
      std::vector<uint8_t> all, o;
      all.reserve(c.fbytes * count);
      const int rc = z.chain(first, last, [&](int, unsigned long long tk) {
        if (int r = z.download(tk, o))
          return 400 + (r < 0 ? -r : r);
        all.insert(all.end(), o.begin(), o.end());
        return 0;
      });
      if (rc)
      {
        std::printf("qchain: error %d\n", rc);
        return 3;
      }
      std::string use;
      for (int t = first - 1; t <= last + 1; t++)
        use += std::to_string(t) + " " + std::to_string((int)usable(c, z.vb(t))) + " " + std::to_string((int)usable(c, z.vf(t))) + "\n";
      if (!write_all(od + "\\qc_out.yuv", all) || !write_all(od + "\\qc_use.txt", std::vector<uint8_t>(use.begin(), use.end())))
        return 4;
      std::printf("qchain done: %d output frames from n = %d\n", count, first);
      return 0;
    }
    const int pthreads = std::getenv("FDI_PAIR_THREADS") ? std::max(1, std::atoi(std::getenv("FDI_PAIR_THREADS"))) : 2;
    const int K = 16, n0 = 4, n1 = std::min(nb - 5, n0 + K - 1), nk = n1 - n0 + 1;
    std::vector<uint8_t> tmp;
    std::vector<double> tot, tmt, ssc, sse, sp1, sp2;
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    for (int r = 0; r < reps; r++)
    {
      // production order
      z.reset();
      auto t0 = clk::now();
      if (int rc = z.chain(n0, n1, nullptr))
      {
        std::printf("qctime: chain error %d\n", rc);
        return 3;
      }
      tot.push_back(ms(t0, clk::now()) / nk);
      const std::vector<uint8_t> serial_last = z.last_frame;
      z.reset();
      t0 = clk::now();
      if (int rc = z.chain_mt(n0, n1, pthreads))
      {
        std::printf("qctime: chain_mt error %d\n", rc);
        return 3;
      }
      tmt.push_back(ms(t0, clk::now()) / nk);
      if (z.last_frame != serial_last)
      {
        std::printf("qctime: the threaded chain's last output frame differs from the serial chain's\n");
        return 3;
      }
      // stage by stage over the same frames
      z.reset();
      t0 = clk::now();
      for (int m = n0 - 2; m <= n1 + 2; m++)
        if (int rc = z.make_sr(m))
          return 3;
      {
        tmp.resize(ys);
        void *d3[3] = { tmp.data(), nullptr, nullptr };
        const int p3[3] = { c.W, 0, 0 };
        if (z.q.download(z.sr[n1 + 2], d3, p3))
          return 3;
      }
      auto t1 = clk::now();
      for (int m = n0 - 2; m <= n1 + 1; m++)
        if (z.pair(m))
          return 3;
      auto t2 = clk::now();
      for (int t = n0 - 1; t <= n1 + 1; t++)
        if (z.pass1(t))
          return 3;
      const auto t2q = clk::now();
      if (z.download(z.c1[n1 + 1], tmp))
        return 3;
      auto t3 = clk::now();
      unsigned long long o = 0;
      for (int n = n0; n <= n1; n++)
        if (z.pass2(n, o))
          return 3;
      const auto t3q = clk::now();
      if (z.download(o, tmp))
        return 3;
      auto t4 = clk::now();
      ssc.push_back(ms(t0, t1) / (nk + 4));
      sse.push_back(ms(t1, t2) / (nk + 3));
      sp1.push_back(ms(t2, t3) / (nk + 2));
      sp2.push_back(ms(t3, t4) / nk);
      std::printf("rep %d: chain %.3f two threads %.3f | search clip %.3f pair %.3f pass1 %.3f pass2 %.3f ms per frame (queued in %.3f / %.3f)\n", r, tot.back(), tmt.back(),
        ssc.back(), sse.back(), sp1.back(), sp2.back(), ms(t2, t2q) / (nk + 2), ms(t3, t3q) / nk);
    }
    auto med = [](std::vector<double> v) {
      std::sort(v.begin(), v.end());
      return v[v.size() / 2];
    };
    auto mn = [](const std::vector<double> &v) { return *std::min_element(v.begin(), v.end()); };
    std::printf("qctime: %d output frames x %d reps, ms per output frame: chain median %.3f min %.3f\n", nk, reps, med(tot), mn(tot));
    std::printf("qctime search side on its own host threads (%d pair threads): chain median %.3f min %.3f\n", pthreads, med(tmt), mn(tmt));
    std::printf("qctime stages (median, ms per frame of the stage): search clip %.3f pair search %.3f pass 1 %.3f pass 2 %.3f "
      "sum %.3f\n", med(ssc), med(sse), med(sp1), med(sp2), med(ssc) + med(sse) + med(sp1) + med(sp2));
    return 0;
  }
}

int main(int argc, char **argv)
{
#ifdef _WIN32
  SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
#endif
  if (argc < 8)
  {
    std::printf("usage: vk_fdi_test <library> <clip dir> <W> <H> <422|420> <tag> <check|copy|time> [args]\n");
    return 1;
  }
  Ctx c;
  void *lib = dynlib::open(argv[1]);
  c.pass = lib ? reinterpret_cast<decltype(c.pass)>(dynlib::symbol(lib, "mvcuda_fdi_pass_host")) : nullptr;
  c.hp_ms = lib ? reinterpret_cast<decltype(c.hp_ms)>(dynlib::symbol(lib, "mvcuda_fdi_halfpel_ms")) : nullptr;
  c.search = lib ? reinterpret_cast<decltype(c.search)>(dynlib::symbol(lib, "mvcuda_fdi_search_host")) : nullptr;
  c.stage_ms = lib ? reinterpret_cast<decltype(c.stage_ms)>(dynlib::symbol(lib, "mvcuda_fdi_search_stage_ms")) : nullptr;
  if (!c.pass)
  {
    std::printf("cannot load the library\n");
    return 1;
  }
  c.dir = argv[2];
  c.W = std::atoi(argv[3]);
  c.H = std::atoi(argv[4]);
  c.cy = std::strcmp(argv[5], "420") == 0 ? 2 : 1;
  c.tag = argv[6];
  c.BX = (c.W - 16) / 8 + 1;
  c.BY = (c.H - 16) / 8 + 1;
  c.fbytes = (size_t)c.W * c.H + 2 * (size_t)(c.W / 2) * (c.H / c.cy);
  const std::string mode = argv[7];
  if (FILE *f = std::fopen((c.dir + "\\nn.yuv").c_str(), "rb"))
    std::fclose(f);
  else
    c.synth = true;
  // the vector sets (optional for the copy stage)
  for (int s = 0; s < 2; s++)
  {
    const std::string path = c.dir + "\\fq_" + c.tag + (s ? "_vf.i32" : "_vb.i32");
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f)
      continue;
    std::fseek(f, 0, SEEK_END);
    const long long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<int> &v = s ? c.vf : c.vb;
    v.resize((size_t)(sz / 4));
    if (std::fread(v.data(), 4, v.size(), f) != v.size())
      v.clear();
    std::fclose(f);
  }
  if (mode == "check" || mode == "copy")
  {
    if (argc < 11)
      return 1;
    return do_check(c, std::atoi(argv[8]), std::atoi(argv[9]), argv[10], mode == "copy");
  }
  if (mode == "time")
  {
    if (argc < 11)
      return 1;
    return do_time(c, std::atoi(argv[8]), std::atoi(argv[9]), std::atoi(argv[10]));
  }
  if (mode == "scheck")
  {
    if (argc < 11)
      return 1;
    return do_scheck(c, std::atoi(argv[8]), std::atoi(argv[9]), argv[10], argc > 11 ? argv[11] : "1,2,6");
  }
  if (mode == "vcheck")
  {
    if (argc < 12)
      return 1;
    return do_vcheck(c, std::atoi(argv[8]), std::atoi(argv[9]), argv[10], argv[11]);
  }
  if (mode == "chain")
  {
    if (argc < 11)
      return 1;
    return do_chain(c, std::atoi(argv[8]), std::atoi(argv[9]), argv[10]);
  }
  if (mode == "stime")
  {
    if (argc < 11)
      return 1;
    return do_stime(c, std::atoi(argv[8]), std::atoi(argv[9]), std::atoi(argv[10]));
  }
  if (mode == "gcheck")
  {
    if (argc < 12)
      return 1;
    return do_gcheck(c, lib, argv[8], std::atoi(argv[9]), std::atoi(argv[10]), argv[11]);
  }
  if (mode == "qcheck")
  {
    if (argc < 11)
      return 1;
    return do_qcheck(c, lib, std::atoi(argv[8]), std::atoi(argv[9]), argv[10], 0);
  }
  if (mode == "qtime")
  {
    if (argc < 9)
      return 1;
    return do_qcheck(c, lib, 0, 0, "", std::max(1, std::atoi(argv[8])));
  }
  if (mode == "qchain")
  {
    if (argc < 11)
      return 1;
    return do_qchain(c, lib, std::atoi(argv[8]), std::atoi(argv[9]), argv[10], 0);
  }
  if (mode == "qctime")
  {
    if (argc < 9)
      return 1;
    return do_qchain(c, lib, 0, 0, "", std::max(1, std::atoi(argv[8])));
  }
  std::printf("unknown mode\n");
  return 1;
}
