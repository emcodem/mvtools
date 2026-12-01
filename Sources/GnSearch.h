// MAnalyseP search engine: a block motion search made of passes over all blocks of a level, where a pass reads only
// the buffers of earlier passes. The blocks inside a pass are independent, so the vectors do not depend on the
// number of threads or on the order in which the blocks are processed. Integer arithmetic only.
//
// Passes per level (coarsest to finest):
//   A  candidates: zero, global vector, own vector of the level above and its 8 neighbours there (scaled up)
//   B  local search: the coarsest level exhaustively around zero, the others in small windows around the best
//      candidates
//   C  regularisation (2 passes): each block chooses among its best vectors of B and its neighbours' vectors, with
//      the vector penalty measured against the component-wise median of the neighbours
//   D  escalation: blocks with a winner on the window edge, an outlier vector or a bad SAD get a wider search, then C
//      once more for these blocks
//   E  half-pel step (finest level, pel 2)
//   F  final SAD: the plain luma SAD at the chosen vector (finest level)
//
// This program is free software; you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation; either version 2 of the License, or
// (at your option) any later version.

#ifndef __MV_GNSEARCH__
#define __MV_GNSEARCH__

#include "types.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

class MVPlane;

// A small persistent thread pool: run() splits [0, count) into ranges and calls fn(begin, end) for each range, on
// the workers and the calling thread, and returns when all ranges are done.
class GnPool
{
public:
  explicit GnPool(int nthreads);
  ~GnPool();
  int threads() const { return _nthreads; }
  void run(int count, const std::function<void(int, int)> &fn);

private:
  void worker();
  void do_ranges();

  int _nthreads;
  std::vector<std::thread> _workers;
  std::mutex _m;
  std::condition_variable _cv_start;
  std::condition_variable _cv_done;
  const std::function<void(int, int)> *_fn = nullptr;
  int _count = 0;
  int _chunk = 1;
  std::atomic<int> _next{ 0 };
  int _busy = 0;           // workers still in the current job
  uint64_t _generation = 0;
  bool _quit = false;
};

struct GnVec
{
  int x;
  int y;
  int sad;
};

struct GnParams
{
  int blk_x, blk_y;     // block size
  int ov_x, ov_y;       // overlap
  int levels;           // number of levels
  int pel;              // 1 or 2 (finest level)
  int lambda;           // as MAnalyse: weight of the vector penalty, given for the block size in use
  int lsad;             // lambda fade limit, already scaled to the block area (lsad * blkarea / 64)
  int pnew;             // penalty of a candidate that is not the predictor, /256
  int pzero;            // penalty of the zero vector, /256
  int pglobal;          // penalty of the global vector, /256
  int plevel;           // lambda scaling per level: 0 none, 1 x2 per level, 2 x4 per level
  bool global;          // global vector candidate
  int radius;           // refine radius of pass C (level units)
  bool debug;           // work counters on stderr
};

// The planes of one level: source and reference luma
struct GnLevelPlanes
{
  const MVPlane *src;
  const MVPlane *ref;
};

class GnSearch
{
public:
  enum Pass { P_B = 0, P_C1, P_C2, P_D, P_C3, P_E, P_F, P_COUNT };

  // nblk_x / nblk_y: block counts of the finest level
  GnSearch(const GnParams &p, int nblk_x, int nblk_y, SADFunction *sad, int nthreads);

  // Words of the vector payload (size, validity, then per level: size word and 3 words per block)
  int payload_words() const;
  void write_default(int *out) const;

  // Runs all passes for one source / reference pair and writes the payload (the MAnalyse layout) to out.
  // planes[l]: level l (0 = finest).
  void search(const GnLevelPlanes *planes, int *out);

  // Work of the last search, per level and pass: positions evaluated and absolute differences
  uint64_t work_pos(int level, int pass) const { return _work_pos[level * P_COUNT + pass]; }
  uint64_t work_diff(int level, int pass) const { return _work_diff[level * P_COUNT + pass]; }
  // blocks flagged by pass D: kind 0 all, 1 window edge, 2 outlier vector, 3 bad SAD
  int flagged(int level, int kind = 0) const { return _flag_count[level * 4 + kind]; }
  int level_blk_x(int level) const { return _lv[level].nbx; }
  int level_blk_y(int level) const { return _lv[level].nby; }
  int threads() const { return _pool.threads(); }

  static const char *pass_name(int pass);

private:
  enum { TOPN = 4 };

  struct Level
  {
    int nbx, nby, nblk;
    int pel;                       // vector units per pixel at this level
    int lambda;                    // lambda of this level before the lsad fade
    std::vector<GnVec> vec[2];     // ping-pong vector buffers
    int cur = 0;                   // index of the buffer holding the current vectors
    std::vector<GnVec> top;        // TOPN best distinct vectors of pass B per block (sad = plain SAD)
    std::vector<uint8_t> ntop;
    std::vector<GnVec> cand;       // pass A candidates, K per block
    std::vector<uint8_t> ncand;
    std::vector<GnVec> pred;       // predictor of pass B (own vector of the level above, scaled), sad = its SAD there
    std::vector<uint8_t> edge;     // winner lies on the edge of the window it was found in
    std::vector<uint8_t> changed;  // pass C1 changed the vector
    std::vector<uint8_t> flag;     // pass D flags of the block: 1 window edge, 2 outlier vector, 4 bad SAD
    std::vector<int> coarse_sad;   // coarsest level: SAD of every position of the exhaustive window
    std::vector<int> limits;       // per block: dx_min, dx_max (exclusive), dy_min, dy_max (exclusive)
  };

  // per block evaluation context (one per thread range)
  struct Ctx;

  void pass_coarsest_b(int l, int b0, int b1);
  void pass_coarsest_global_select(int l, int b0, int b1);
  void pass_a(int l, int b0, int b1);
  void pass_b(int l, int b0, int b1);
  void pass_c(int l, int b0, int b1, int mode); // mode 0: all blocks, 1: skip unchanged neighbourhoods, 2: flagged only
  void pass_d(int l, int b0, int b1);
  void pass_e(int l, int b0, int b1);
  void pass_f(int l, int b0, int b1);

  void compute_limits(int l, const GnLevelPlanes &pl);
  GnVec global_from(const std::vector<GnVec> &v, int nblk, int scale) const;

  // cost of vector v with plain SAD sad, against predictor p with the faded lambda lam
  int64_t cost(int vx, int vy, int sad, int px, int py, int lam) const;
  int lambda_fade(int lambda, int sad_p) const;
  void run(int l, int pass, const std::function<void(int, int)> &fn);
  void add_work(int l, int pass, uint64_t pos);

  GnParams _p;
  SADFunction *_sad;
  GnPool _pool;
  std::vector<Level> _lv;
  const GnLevelPlanes *_planes = nullptr;
  GnVec _global = { 0, 0, 0 };     // global vector of the level being searched
  int _area;
  int _radius0 = 8;                // exhaustive radius of the coarsest level
  std::vector<std::atomic<uint64_t>> _work_pos;
  std::vector<std::atomic<uint64_t>> _work_diff;
  std::vector<int> _flag_count;
};

#endif // __MV_GNSEARCH__
