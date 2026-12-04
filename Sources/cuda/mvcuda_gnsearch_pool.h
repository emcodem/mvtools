// CudaMAnalyseP on CUDA: the pooled search contexts (buffers and executable graph per in-flight search) and the graph
// replay of a search's dispatch sequence, shared by the search engines (mvcuda_gnsearch_slang.cu,
// mvcuda_gnsearch1_slang.cu). Include after mvg.h and mvcuda_internal.h. One pool list for the whole library (the
// mutex and the list are function-local statics of inline functions).
#pragma once
#ifndef MVG_VULKAN
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

namespace mvc_gnpool
{
  // MVG_GNS_GRAPH=0: the CUDA path issues every dispatch of a search itself instead of replaying a graph
  inline bool graph_on()
  {
    static const bool r = [] {
      const char *e = std::getenv("MVG_GNS_GRAPH");
      return !(e && e[0] == '0');
    }();
    return r;
  }

  // One in-flight search of a configuration: its own workspace, payload and pinned stage buffers and its own executable
  // graph. A context belongs to one search from acquire to release; the search's stream has finished by the release
  // (leased_call waits for it), so the next search that takes the context may update and relaunch its graph and reuse its
  // buffers at once. Searches running at the same time have different contexts: they share no writable memory, and none
  // updates or relaunches a graph that is still running (that would make cudaGraphLaunch wait for the earlier run and
  // serialise all searches).
  // A recorded dispatch of the graph: its node, kernel, grid, block and the argument bytes the node holds now.
  struct GnNode
  {
    cudaGraphNode_t node = nullptr;
    const void *fn = nullptr;
    dim3 grid, block;
    std::vector<unsigned char> arg; // the arguments one after the other (sizes fixed by the kernel)
  };

  struct GnCtx
  {
    int *ws = nullptr, *pay = nullptr, *stage = nullptr;
    cudaGraph_t graph = nullptr; // kept: exec's nodes are addressed through the nodes of the graph it was made from
    cudaGraphExec_t exec = nullptr;
    std::vector<GnNode> nodes;
    bool busy = false;
  };

  // The contexts of one configuration (key: the super and search parameters, which fix the buffer sizes). warm: the
  // kernels were issued directly once (they are loaded); off: graph capture failed, direct dispatches only.
  struct GnPool
  {
    std::string key;
    size_t ws_bytes = 0, pay_bytes = 0;
    std::vector<GnCtx *> ctx;
    bool warm = false, off = false;
  };

  // up to this many searches of one configuration in flight; one more waits for a context to be released
  const int POOL_CAP = 16;

  inline std::mutex &pool_mu()
  {
    static std::mutex m;
    return m;
  }
  inline std::condition_variable &pool_cv()
  {
    static std::condition_variable cv;
    return cv;
  }
  // allocated on first use and never destroyed at process exit (the CUDA context may be gone then); emptied by
  // gnsearch_pool_clear when the last GPU filter goes away
  inline std::vector<GnPool *> *&pools()
  {
    static std::vector<GnPool *> *p = nullptr;
    return p;
  }

  inline void ctx_free(GnCtx *c, size_t ws_bytes, size_t pay_bytes)
  {
    if (c->exec)
      cudaGraphExecDestroy(c->exec);
    if (c->graph)
      cudaGraphDestroy(c->graph);
    if (c->ws)
      mvc::dev_free(c->ws, ws_bytes);
    if (c->pay)
      mvc::dev_free(c->pay, pay_bytes);
    if (c->stage)
      mvc::pin_free(c->stage, pay_bytes);
    delete c;
  }

  // An idle context of the configuration key (a new one while fewer than POOL_CAP exist, else waits for a release);
  // nullptr when the buffers cannot be allocated.
  inline GnCtx *ctx_acquire(const std::string &key, size_t ws_bytes, size_t pay_bytes, GnPool *&pool)
  {
    std::unique_lock<std::mutex> lk(pool_mu());
    if (!pools())
      pools() = new std::vector<GnPool *>();
    GnPool *p = nullptr;
    for (GnPool *x : *pools())
      if (x->key == key)
        p = x;
    if (!p)
    {
      p = new GnPool();
      p->key = key;
      p->ws_bytes = ws_bytes;
      p->pay_bytes = pay_bytes;
      pools()->push_back(p);
    }
    for (;;)
    {
      for (GnCtx *c : p->ctx)
        if (!c->busy)
        {
          c->busy = true;
          pool = p;
          return c;
        }
      if ((int)p->ctx.size() < POOL_CAP)
      {
        GnCtx *c = new GnCtx();
        c->ws = (int *)mvc::dev_alloc(ws_bytes);
        c->pay = (int *)mvc::dev_alloc(pay_bytes);
        c->stage = (int *)mvc::pin_alloc(pay_bytes);
        if (!c->ws || !c->pay || !c->stage)
        {
          ctx_free(c, ws_bytes, pay_bytes);
          return nullptr;
        }
        c->busy = true;
        p->ctx.push_back(c);
        pool = p;
        return c;
      }
      pool_cv().wait(lk);
    }
  }

  // call once the search's stream has finished
  inline void ctx_release(GnCtx *c)
  {
    {
      std::lock_guard<std::mutex> lk(pool_mu());
      c->busy = false;
    }
    pool_cv().notify_one();
  }

  // The dispatches of issue() on st through the executable graph of context c of pool p: the first call of a
  // configuration issues them directly (the kernels are loaded then). Later calls collect the dispatches as a list
  // (host-side argument packing only, no capture), and relaunch c's graph after patching only the kernel nodes whose
  // arguments changed (the plane pointers of the new pictures; the context's own buffers never change), so a call
  // costs a few node parameter writes and one graph launch. The graph is built once per context from the list (one
  // kernel node per dispatch, in stream order) and again only if the list stops matching it. A failed build issues
  // directly and turns the graph off for that configuration.
  template <class F>
  cudaError_t graph_run(cudaStream_t st, GnPool *p, GnCtx *c, F &&issue)
  {
    if (!graph_on())
      return issue();
    auto set_off = [&] {
      std::lock_guard<std::mutex> lk(pool_mu());
      p->off = true;
    };
    {
      std::unique_lock<std::mutex> lk(pool_mu());
      if (p->off || !p->warm)
      {
        p->warm = true;
        lk.unlock();
        return issue();
      }
    }
    // the dispatches of this search as a list (nothing is issued while mvg collects)
    mvg::Chain ops;
    {
      mvg::Chain *const prev = mvg::collecting();
      mvg::collecting() = &ops;
      const cudaError_t e = issue();
      mvg::collecting() = prev;
      if (e != cudaSuccess)
        return e;
    }
    auto args_of = [](mvg::Args &a, std::vector<unsigned char> &out) {
      out.clear();
      for (int i = 0; i < a.count(); i++)
      {
        const unsigned char *d = (const unsigned char *)a.data(i);
        out.insert(out.end(), d, d + a.size(i));
      }
    };
    auto same_shape = [](const dim3 &x, const dim3 &y) { return x.x == y.x && x.y == y.y && x.z == y.z; };
    auto params = [](mvg::ChainOp &op) {
      cudaKernelNodeParams kp = {};
      kp.func = (void *)op.k.fn;
      kp.gridDim = op.grid;
      kp.blockDim = op.block;
      kp.sharedMemBytes = 0;
      kp.kernelParams = op.args.ptrs();
      kp.extra = nullptr;
      return kp;
    };
    std::vector<unsigned char> bytes;
    // the same kernels and launch shapes as recorded (the configuration fixes them): patch the nodes whose arguments
    // differ (the planes of the new pictures) in the executable graph, then launch it
    bool fits = c->exec && ops.size() == c->nodes.size();
    for (size_t i = 0; fits && i < ops.size(); i++)
      fits = !ops[i]->seq && ops[i]->k.fn == c->nodes[i].fn && same_shape(ops[i]->grid, c->nodes[i].grid)
        && same_shape(ops[i]->block, c->nodes[i].block);
    if (fits)
    {
      for (size_t i = 0; fits && i < ops.size(); i++)
      {
        args_of(ops[i]->args, bytes);
        if (bytes == c->nodes[i].arg)
          continue;
        const cudaKernelNodeParams kp = params(*ops[i]);
        if (cudaGraphExecKernelNodeSetParams(c->exec, c->nodes[i].node, &kp) != cudaSuccess)
        {
          cudaGetLastError();
          fits = false;
        }
        else
          c->nodes[i].arg.swap(bytes);
      }
      if (fits)
        return cudaGraphLaunch(c->exec, st);
    }
    // (re)build: one kernel node per dispatch, each after the previous one (the order of the stream)
    if (c->exec)
      cudaGraphExecDestroy(c->exec);
    if (c->graph)
      cudaGraphDestroy(c->graph);
    c->exec = nullptr;
    c->graph = nullptr;
    c->nodes.clear();
    bool ok = cudaGraphCreate(&c->graph, 0) == cudaSuccess;
    for (size_t i = 0; ok && i < ops.size(); i++)
    {
      GnNode n;
      n.fn = ops[i]->k.fn;
      n.grid = ops[i]->grid;
      n.block = ops[i]->block;
      args_of(ops[i]->args, n.arg);
      const cudaKernelNodeParams kp = params(*ops[i]);
      const cudaGraphNode_t dep = i ? c->nodes.back().node : nullptr;
      ok = !ops[i]->seq && cudaGraphAddKernelNode(&n.node, c->graph, i ? &dep : nullptr, i ? 1 : 0, &kp) == cudaSuccess;
      c->nodes.push_back(std::move(n));
    }
    if (ok)
      ok = cudaGraphInstantiate(&c->exec, c->graph, 0) == cudaSuccess;
    if (!ok)
    {
      cudaGetLastError();
      if (c->exec)
        cudaGraphExecDestroy(c->exec);
      if (c->graph)
        cudaGraphDestroy(c->graph);
      c->exec = nullptr;
      c->graph = nullptr;
      c->nodes.clear();
      set_off();
      return issue();
    }
    return cudaGraphLaunch(c->exec, st);
  }

  // Frees the pooled contexts (buffers and executable graphs) of every engine; a context still in use (not expected
  // then) and its pool are kept.
  inline void pool_clear()
  {
    std::lock_guard<std::mutex> lk(pool_mu());
    if (!pools())
      return;
    std::vector<GnPool *> keep;
    for (GnPool *p : *pools())
    {
      std::vector<GnCtx *> busy;
      for (GnCtx *c : p->ctx)
        if (c->busy)
          busy.push_back(c);
        else
          ctx_free(c, p->ws_bytes, p->pay_bytes);
      p->ctx = busy;
      if (busy.empty())
        delete p;
      else
        keep.push_back(p);
    }
    *pools() = keep;
  }
}
#endif
