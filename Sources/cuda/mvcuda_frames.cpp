// Device frames behind tokens: the registry with its byte budget and
// LRU eviction, host upload / download, and the producer table used to make an evicted frame again.

#include "mvcuda_internal.h"
#include "mvcuda_fields_slang.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <algorithm>
#include <map>
#include <mutex>
#include <optional>
#if defined(_M_X64) || defined(__x86_64__) || defined(__SSE2__)
#include <emmintrin.h>
#endif
#include <unordered_map>
#include <vector>

namespace mvc
{
  namespace
  {
    struct Slot
    {
      std::shared_ptr<DevFrame> fr;
      std::list<unsigned long long>::iterator lru;
      unsigned long long used_at; // g_put_bytes at the last put / lookup (reuse distance, budget_on_miss)
      unsigned long long key;     // frame_key (g_latest)
      unsigned long long ukey;    // upload key (g_keyed), 0 = none
      bool read;                  // looked up at least once since it was put
    };

    std::mutex g_mutex;
    std::unordered_map<unsigned long long, Slot> g_frames;
    std::list<unsigned long long> g_lru;     // front = most recently used
    size_t g_unread_bytes = 0; // pictures of the registered frames nobody has read yet (Slot::read)
    size_t g_bytes = 0;
    struct Pin
    {
      std::shared_ptr<DevFrame> fr;
      int count = 0; // mvcuda_token_pin
      int refs = 0;  // mvcuda_token_ref
    };
    std::unordered_map<unsigned long long, Pin> g_pins; // pinned or referenced: reachable also after eviction
    size_t g_ref_bytes = 0; // of the referenced frames that were evicted (the others are in g_bytes)
    std::atomic<unsigned long long> g_next_token{ 1 };
    MvCudaFrameStats g_stats = {};

    struct Producer
    {
      MvCudaRegenFn fn;
      void *user;
      unsigned long long environment; // mvcuda_producer_environment, 0: unknown
    };
    std::mutex g_prod_mutex;
    std::unordered_map<unsigned long long, Producer> g_producers;
    // regenerations running per producer (guarded by g_prod_mutex): mvcuda_producer_unregister waits for them, so a
    // filter can unregister in its destructor while another thread is still inside its regeneration function
    std::unordered_map<unsigned long long, int> g_prod_running;
    std::condition_variable g_prod_cv;
    thread_local std::vector<unsigned long long> t_regen_producers; // producers this thread is regenerating for
    std::atomic<unsigned long long> g_next_producer{ 1 };

    // The last frames each thread created stay reachable for that thread even when other threads evict them from the
    // registry: a thread that has just made (or regenerated) a frame can always read it, also with a tiny budget and many
    // Prefetch threads. Without this, a regenerated frame could be evicted again before its download.
    const int HOLDS = 8;
    struct Held
    {
      unsigned long long token = 0;
      std::shared_ptr<DevFrame> fr;
    };
    thread_local Held t_held[HOLDS];
    thread_local unsigned t_held_pos = 0;

    // Byte budget of the registry. MVCUDA_CACHE_MB: fixed. Otherwise it starts at BUDGET_START and grows while frames
    // have to be made again after their eviction (budget_count_put / budget_count_regen), up to budget_cap(): a chain needs
    // from about 256 MB (QTGMC Fast PAL) to well over 512 MB (Slower / Placebo HD), and a budget far above the working set
    // only keeps VRAM.
    const size_t BUDGET_START = (size_t)256 << 20;
    const long long *budget_fixed_mb()
    {
      static const long long v = [] {
        const char *e = std::getenv("MVCUDA_CACHE_MB");
        return e ? std::atoll(e) : 0LL;
      }();
      return v ? &v : nullptr;
    }
    size_t budget_cap();
    std::atomic<size_t> g_budget{ 0 };
    // After an allocation failed: what the registry may hold instead, when that is less (make_room lowers it). It rises
    // slowly again with the frames put (frame_put), as the memory may only have been short for a while.
    size_t g_pressed = SIZE_MAX; // (under g_mutex)
    std::atomic<size_t> g_short{ 0 }; // size of the last allocation that did not fit (mvcuda_memory_shortage)
    std::atomic<bool> g_wanted{ false }; // an allocation failed where nothing could be given back (leased_call does it)
    thread_local int t_no_wait = 0;      // NoWait

    size_t budget()
    {
      size_t b = g_budget.load(std::memory_order_relaxed);
      if (b)
        return b;
      if (const long long *mb = budget_fixed_mb())
        b = (size_t)(*mb < 1 ? 1 : *mb) << 20;
      else
      {
        const size_t cap = budget_cap();
        b = BUDGET_START < cap ? BUDGET_START : cap;
      }
      size_t expected = 0;
      g_budget.compare_exchange_strong(expected, b);
      return g_budget.load();
    }

    // Growth by reuse distance (under g_mutex). Below the working set frames are made again many times per output frame,
    // and that feeds itself (every regenerated frame evicts another one): QTGMC Slower HD made 160,000 regenerations and
    // took 8x the time at 768 MB, 6 regenerations at 1024 MB. The registry remembers evicted tokens ("ghosts") with the
    // bytes put up to their last use; a lookup of an evicted token gives the bytes put since then, the budget LRU would
    // have needed to keep it. A few such lookups happen at any budget, with distances that grow with the run time (frames
    // evicted early, asked for again much later through AviSynth's own caches: about 5 per 512 frames made); growing on
    // every one ran the budget to the cap. A shortage gives several per frame made, and windows of 512 reacted too late
    // (HD runs fell into lasting regeneration storms). So per window of BUDGET_WINDOW frames made, at least BUDGET_MISSES
    // lookups of evicted tokens raise the budget to 1.25 times their median distance, at least by half (the cap if that
    // is beyond it). Lookups made inside a regeneration (of its inputs) do not count: one late request of an old frame
    // cascades into many (QTGMC Placebo PAL: 2 regenerations at a fixed 384 MB, 1,200 and the cap when they counted).
    // The first frame sets the start: at least BUDGET_START_FRAMES frames of its size, but not above BUDGET_START_MAX (UHD
    // frames: 128 of them are 4 GB, while the uc_FRC chain, its super pyramids counted, runs as fast with 1 GB; larger
    // needs grow the budget as above).
    const unsigned BUDGET_WINDOW = 64, BUDGET_MISSES = 8, BUDGET_START_FRAMES = 128;
    const size_t BUDGET_START_MAX = (size_t)1024 << 20;
    const unsigned BUDGET_CAP_FRAMES = 256; // budget_cap()
    std::atomic<size_t> g_max_frame_bytes{ 0 }; // largest frame put so far (bytes, without sub-pel extras)
    unsigned long long g_put_bytes = 0;                       // bytes of all frames put so far
    unsigned g_window_puts = 0;
    std::vector<unsigned long long> *g_window_dist = new std::vector<unsigned long long>; // miss distances of the window
    struct Ghost
    {
      unsigned long long used_at, key; // g_put_bytes at the last use; frame_key of its (producer, frame) or 0
    };
    std::unordered_map<unsigned long long, Ghost> *g_ghost = new std::unordered_map<unsigned long long, Ghost>;
    // Newest live token of each (producer, frame): AviSynth's frame caches keep handing out a token frame after its device
    // frame was evicted; when the frame was made again meanwhile (a regeneration, under a new token), a lookup of the old
    // token finds the new one. Without this every consumer of the cached frame made it again: once begun, regeneration
    // storms went on after the budget had grown (QTGMC Placebo HD: up to 60,000 regenerations at a 4 GB budget that,
    // fixed from the start, needed none). Same content: a producer makes frame n bit-identically every time.
    std::unordered_map<unsigned long long, unsigned long long> *g_latest = new std::unordered_map<unsigned long long, unsigned long long>;
    unsigned long long frame_key(unsigned long long producer, int frame)
    {
      return producer ? (producer << 32) ^ (unsigned)frame : 0;
    }
    // Pictures uploaded under a content key (mvcuda_frame_upload_keyed): key -> token of the live frame. The GPU filters of
    // mvtools that read the same host picture (both MAnalyse directions, MRecalculate, MFlowFps, ...) share one upload.
    std::unordered_map<unsigned long long, unsigned long long> *g_keyed = new std::unordered_map<unsigned long long, unsigned long long>;
    // The keys whose picture a thread is uploading now: other threads that want it wait for that upload
    std::vector<unsigned long long> *g_uploading = new std::vector<unsigned long long>;
    std::condition_variable *g_uploading_cv = new std::condition_variable;
    struct Uploading // (made under g_mutex) one entry of g_uploading, taken out when the upload has ended, also a failed one
    {
      unsigned long long key;
      explicit Uploading(unsigned long long k) : key(k) { g_uploading->push_back(k); }
      Uploading(const Uploading &) = delete;
      Uploading &operator=(const Uploading &) = delete;
      ~Uploading()
      {
        std::lock_guard<std::mutex> lk(g_mutex);
        g_uploading->erase(std::find(g_uploading->begin(), g_uploading->end(), key));
        g_uploading_cv->notify_all();
      }
    };
    std::list<unsigned long long> *g_ghost_order = new std::list<unsigned long long>; // eviction order, oldest first
    const size_t GHOSTS = 65536;
    thread_local int t_regen_depth = 0; // regenerations this thread is inside (mvcuda_token_regenerate)

    void ghost_add(unsigned long long token, unsigned long long used_at, unsigned long long key)
    {
      (*g_ghost)[token] = Ghost{ used_at, key };
      g_ghost_order->push_back(token);
      if (g_ghost_order->size() > GHOSTS)
      {
        g_ghost->erase(g_ghost_order->front());
        g_ghost_order->pop_front();
      }
    }

    void budget_on_miss(unsigned long long token)
    {
      if (budget_fixed_mb())
        return;
      auto it = g_ghost->find(token);
      if (it != g_ghost->end() && g_window_dist->size() < 4096)
        g_window_dist->push_back(g_put_bytes - it->second.used_at);
    }

    // A consumer found its frame near the end of the LRU order (reuse distance above 80% of the budget): the working set
    // reaches the budget, so grow to 1.5 times that distance before evictions turn into regenerations. Misses come too
    // late for that (a regeneration storm has begun, and once begun it went on after the budget had grown) and include
    // the late requests of old frames; hits do not. The first read of a frame does not count: unread frames are protected
    // from eviction (evict_to), so a long wait for it (behind a thread pool) does not ask for a larger budget.
    void budget_on_hit(unsigned long long dist)
    {
      if (budget_fixed_mb())
        return;
      const size_t b = budget();
      if (dist * 5 <= (unsigned long long)b * 4)
        return;
      const size_t want = (size_t)(dist + dist / 2), cap = budget_cap();
      if (want > b)
        g_budget.store(want < cap ? want : cap);
    }

    void budget_on_put(size_t frame_bytes)
    {
      if (frame_bytes > g_max_frame_bytes.load(std::memory_order_relaxed))
        g_max_frame_bytes.store(frame_bytes, std::memory_order_relaxed);
      if (budget_fixed_mb())
        return;
      if (g_put_bytes == frame_bytes) // the first frame
      {
        size_t start = (size_t)BUDGET_START_FRAMES * frame_bytes;
        const size_t cap = budget_cap();
        if (start > BUDGET_START_MAX)
          start = BUDGET_START_MAX;
        if (start > budget())
          g_budget.store(start < cap ? start : cap);
      }
      if (++g_window_puts < BUDGET_WINDOW)
        return;
      std::vector<unsigned long long> &d = *g_window_dist;
      if (d.size() >= BUDGET_MISSES)
      {
        std::nth_element(d.begin(), d.begin() + d.size() / 2, d.end());
        const unsigned long long med = d[d.size() / 2];
        const size_t cap = budget_cap(), b = budget();
        size_t want = (size_t)(med + med / 4);
        if (want < b + b / 2)
          want = b + b / 2;
        g_budget.store(want < cap ? want : cap);
      }
      d.clear();
      g_window_puts = 0;
    }

    size_t budget_cap()
    {
      static const size_t b = [] {
        if (const long long *mb = budget_fixed_mb())
          return (size_t)(*mb < 1 ? 1 : *mb) << 20;
        // Tokens are read shortly after they are made, so the registry needs a few hundred frames, not the whole card:
        // a large budget means freed frames almost never come back to the pipeline pool, and every new frame costs a
        // cudaMalloc, which synchronises the device and stalls every thread's launches (measured: 15900 mallocs and
        // 100 us per launch instead of 13 us in QTGMC Fast). Frames evicted too early are made again by their producers.
        // The budget grows only as far as a chain needs it (budget_count_put), so the cap is the limit for the largest
        // chains: QTGMC Placebo HD 4:2:2 needs a little more than 2 GB (35 regenerations at 2 GB, sometimes a lasting
        // regeneration storm; none at 3 GB). A third of the free memory at first use is the hard limit.
        size_t free_b = 0, total_b = 0;
        if (use_device() && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess)
          return free_b / 3;
        return (size_t)256 << 20;
      }();
      if (budget_fixed_mb())
        return b;
      // Below that limit the cap is 4 GB, or BUDGET_CAP_FRAMES times the largest frame put so far if that is more: the
      // working set grows with the frame size, and a flat 4 GB made UHD QTGMC Slow (TR2 1, SubPel 2: pel-2 sub-pel planes
      // of two super clips, 5-6 GB of device frames) evict and make frames again all the time (105 instead of 200 fps).
      // Largest frames: UHD 10 bit 4:2:2 picture 33 MB, its super frame about 45 MB -> 8.4-11.5 GB; HD super frames about
      // 12 MB -> 3 GB, so HD keeps 4 GB. Evaluated on every use, so the cap follows the first large frame.
      const size_t floor_cap = (size_t)4096 << 20;
      size_t cap = (size_t)BUDGET_CAP_FRAMES * g_max_frame_bytes.load(std::memory_order_relaxed);
      if (cap < floor_cap)
        cap = floor_cap;
      return b < cap ? b : cap;
    }

    int current_device()
    {
      int d = -1;
      cudaGetDevice(&d);
      return d;
    }

    bool valid_format(const MvCudaFrameFormat &f)
    {
      return f.width > 0 && f.height > 0 && (f.planes == 1 || f.planes == 3) && (f.bytes_per_sample == 1 || f.bytes_per_sample == 2)
        && f.bits_per_sample >= 8 && f.bits_per_sample <= 16 && (f.bits_per_sample <= 8) == (f.bytes_per_sample == 1)
        && (f.planes == 1 || ((f.x_ratio_uv == 1 || f.x_ratio_uv == 2) && (f.y_ratio_uv == 1 || f.y_ratio_uv == 2)
          && f.width % f.x_ratio_uv == 0 && f.height % f.y_ratio_uv == 0));
    }

    // the formats only other plugins' frames have (MVCUDA_FMT_*)
    bool valid_foreign_format(const MvCudaFrameFormat &f)
    {
      const int bits = MVCUDA_FMT_BITS(f.bits_per_sample), n = MVCUDA_FMT_PER_PIXEL(f.bits_per_sample);
      const bool flt = (f.bits_per_sample & MVCUDA_FMT_FLOAT) != 0, rgb = (f.bits_per_sample & MVCUDA_FMT_RGB) != 0;
      if (f.width <= 0 || f.height <= 0 || (f.bits_per_sample & ~(0xff | MVCUDA_FMT_FLOAT | MVCUDA_FMT_RGB | MVCUDA_FMT_PACKED(7))))
        return false;
      if (flt ? (bits != 16 && bits != 32) : (bits < 8 || bits > 32))
        return false;
      if (f.bytes_per_sample != (bits <= 8 ? 1 : bits <= 16 ? 2 : 4))
        return false;
      if (n)
        return f.planes == 1 && !flt && (bits == 8 || bits == 16) && (rgb ? n == 3 || n == 4 : n == 2 && bits == 8 && f.width % 2 == 0);
      if (f.planes == 1)
        return !rgb;
      const auto ratio = [](int r) { return r == 1 || r == 2 || r == 4; };
      return (f.planes == 3 || f.planes == 4) && ratio(f.x_ratio_uv) && ratio(f.y_ratio_uv) && f.width % f.x_ratio_uv == 0
        && f.height % f.y_ratio_uv == 0 && (!rgb || (f.x_ratio_uv == 1 && f.y_ratio_uv == 1));
    }
  }

  namespace
  {
    // free pipeline buffers by size. Deliberately never destroyed: the frame registry (a static object too) returns its
    // buffers here while it is destroyed at process exit, and the order of static destruction would otherwise free the
    // pool first.
    struct PipePool
    {
      std::mutex m;
      std::unordered_multimap<size_t, void *> free;
    };
    PipePool &pipe_pool()
    {
      static PipePool *p = new PipePool;
      return *p;
    }
  }

  namespace
  {
    // event objects for the copy ordering; reused (creating and destroying them per copy cost about 0.4 ms per frame
    // under contention). Re-recording is safe: a stream wait binds to the recording current at the time of the wait.
    std::mutex g_event_mutex;
    std::vector<cudaEvent_t> *g_events = new std::vector<cudaEvent_t>; // never destroyed (static destruction order)
  }

  cudaEvent_t event_get()
    {
      {
        std::lock_guard<std::mutex> lk(g_event_mutex);
        if (!g_events->empty())
        {
          cudaEvent_t e = g_events->back();
          g_events->pop_back();
          return e;
        }
      }
      cudaEvent_t e = nullptr;
      // blocking sync: a host wait sleeps instead of spinning (the device flag does not cover events)
      if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming | cudaEventBlockingSync) != cudaSuccess)
        e = nullptr;
      return e;
    }

  void event_put(cudaEvent_t e)
  {
    if (!e)
      return;
    std::lock_guard<std::mutex> lk(g_event_mutex);
    g_events->push_back(e);
  }

  namespace
  {
    // Buffers whose last use is queued on the pipeline stream: pinned staging buffers (their copy) and upload buffers
    // (up_alloc: their readers). They return to their pools once that work has run. Only the submitter thread touches
    // these lists: pin_release_after / up_release collect buffers, pin_seal records one event for the collected batch (when
    // the queue runs empty or the batch is large), pin_reclaim polls the events.
    struct Release
    {
      void *p;
      size_t bytes;
      bool up;    // upload buffer, else pinned staging buffer
      std::shared_ptr<void> keep = nullptr; // an object held until then (p is null)
    };
    struct PinBatch
    {
      std::vector<Release> bufs;
      cudaEvent_t ev;
    };
    std::vector<Release> *g_unsealed = new std::vector<Release>; // never destroyed (static destruction order)
    std::vector<PinBatch> *g_pending = new std::vector<PinBatch>;

    // upload buffers free on the device, by size
    std::mutex g_up_mutex;
    std::multimap<size_t, void *> *g_up = new std::multimap<size_t, void *>;

    void release_now(const Release &r)
    {
      if (!r.p)
        return; // the object goes with the list entry
      if (r.up)
      {
        std::lock_guard<std::mutex> lk(g_up_mutex);
        g_up->emplace(r.bytes, r.p);
      }
      else
        pin_free(r.p, r.bytes);
    }

    void pin_reclaim()
    {
      for (size_t i = 0; i < g_pending->size();)
      {
        PinBatch &b = (*g_pending)[i];
        if (cudaEventQuery(b.ev) == cudaSuccess) // cudaErrorNotReady is not recorded as an error
        {
          for (const Release &r : b.bufs)
            release_now(r);
          event_put(b.ev);
          b = std::move(g_pending->back());
          g_pending->pop_back();
        }
        else
          i++;
      }
    }

    void pin_seal(cudaStream_t s)
    {
      if (g_unsealed->empty())
        return;
      PinBatch b;
      b.ev = event_get();
      if (!b.ev || cudaEventRecord(b.ev, s) != cudaSuccess)
      {
        cudaStreamSynchronize(s);
        for (const Release &r : *g_unsealed)
          release_now(r);
        g_unsealed->clear();
        event_put(b.ev);
        return;
      }
      b.bufs.swap(*g_unsealed);
      g_pending->push_back(std::move(b));
    }

    // the pinned buffer p goes back to the pool once the work queued on the pipeline stream so far has run (called by
    // pipeline ops only)
    void pin_release_after(void *p, size_t bytes, cudaStream_t)
    {
      g_unsealed->push_back(Release{ p, bytes, false });
    }

    cudaStream_t upload_stream()
    {
      static cudaStream_t s = [] {
        cudaStream_t st = nullptr;
        if (!use_device() || cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess)
          st = nullptr;
        return st;
      }();
      return s;
    }
  }

  // ---- upload buffers ----------------------------------------------------------------------------------------------
  // Host data (source frames, per-block tables) is copied on the upload stream as soon as it is ready, ahead of the
  // pipeline stream, which then only waits for an event (a copy between its kernels costs an engine switch and the copy
  // time on the critical stream). That needs destination buffers no queued pipeline work still uses: up_alloc takes them
  // from a pool that up_free refills only once the pipeline stream has passed the buffer's last use.
  void *up_alloc(size_t bytes)
  {
    {
      std::lock_guard<std::mutex> lk(g_up_mutex);
      auto it = g_up->find(bytes);
      if (it != g_up->end())
      {
        void *p = it->second;
        g_up->erase(it);
        return p;
      }
    }
    return new_buffer(bytes);
  }

  void up_free(void *p, size_t bytes)
  {
    if (p)
      pipe_submit([p, bytes](cudaStream_t) { g_unsealed->push_back(Release{ p, bytes, true }); });
  }

  // copies pinned host memory to an upload buffer on the upload stream now and orders the pipeline stream after it;
  // the pinned buffer returns to its pool afterwards. done: null, or receives an event of its own recorded after the copy
  // (readers outside the pipeline wait for that, not for the pipeline). False when the copy could not be queued (nothing
  // queued then).
  bool up_copy(void *d, void *pin, size_t bytes, cudaEvent_t *done = nullptr)
  {
    const cudaStream_t us = upload_stream();
    cudaEvent_t e = us ? event_get() : nullptr;
    cudaEvent_t own = (e && done) ? event_get() : nullptr;
    if (!e || (done && !own))
    {
      event_put(e);
      return false;
    }
    if (cudaMemcpyAsync(d, pin, bytes, cudaMemcpyHostToDevice, us) != cudaSuccess || cudaEventRecord(e, us) != cudaSuccess
      || (own && cudaEventRecord(own, us) != cudaSuccess))
    {
      cudaGetLastError();
      cudaStreamSynchronize(us);
      event_put(e);
      event_put(own);
      return false;
    }
    if (done)
      *done = own;
    pipe_submit([e, pin, bytes](cudaStream_t s) {
      cudaStreamWaitEvent(s, e, 0);
      event_put(e); // a later re-recording does not affect this wait
      pin_release_after(pin, bytes, s);
    });
    return true;
  }
  // up_copy's ordering for a frame another stream has filled: fr.up_done for readers outside the pipeline, a wait of the
  // pipeline stream for the others
  bool frame_written(DevFrame &fr, cudaStream_t s)
  {
    cudaEvent_t e = event_get();
    cudaEvent_t own = e ? event_get() : nullptr;
    if (!own || cudaEventRecord(e, s) != cudaSuccess || cudaEventRecord(own, s) != cudaSuccess)
    {
      cudaGetLastError();
      cudaStreamSynchronize(s);
      event_put(e);
      event_put(own);
      return false;
    }
    fr.up_done = own;
    pipe_submit([e](cudaStream_t ps) {
      cudaStreamWaitEvent(ps, e, 0);
      event_put(e);
    });
    return true;
  }
  // ---- the pipeline submitter ----------------------------------------------------------------------------------------
  // With 12+ Prefetch threads each issuing ~50 small pipeline operations per frame, the threads mostly waited for the
  // driver's launch lock (cudaLaunchKernel at 80-160 us instead of 5). Now one thread issues every pipeline operation, in
  // submission order (the order that already defines correctness); the worker threads only queue closures.
  //
  // Process exit. On Linux exit() runs the static destructors (the GPU library's own included) while this detached thread
  // still runs; ops queued by filters released at exit would then call into a runtime being torn down and crash. An
  // atexit handler, registered after the runtime initialised and so run before its teardown, sets g_exiting and waits
  // (bounded) for the op in progress; from then on nothing touches the GPU: queued ops are leaked, not run (their device
  // memory goes with the process), and waiters return. On Windows ExitProcess has already ended this thread when the
  // handler runs, so it only sets the flag.
  namespace
  {
    std::atomic<bool> g_exiting{ false };

    // keeps ops (and what they hold) alive forever: destroying them may release device memory through the runtime
    template <typename T>
    void leak(T &&v)
    {
      new T(std::move(v));
    }

    void submitter_at_exit();

    struct Submitter
    {
      std::mutex m;
      std::condition_variable cv;
      std::vector<std::function<void(cudaStream_t)>> q;
      std::atomic<bool> busy{ false };             // the submitter is issuing a batch
      std::atomic<size_t> after{ 0 };              // ops of the batch after the one running (submitter thread writes)
      unsigned long long queued = 0;               // ops queued so far = sequence number of the last one (under m)

      // Marks: events recorded on the pipeline stream right after a given op, on demand (mark_after). A consumer outside
      // the pipeline (analysis, download) waits for the op that made its frame, not for everything queued.
      static const int MARKS = 32;
      std::mutex mark_m;
      std::condition_variable mark_cv;
      cudaEvent_t mark_ev[MARKS] = {};
      unsigned long long mark_seq[MARKS] = {};
      int mark_next = 0;
      unsigned long long marked = 0;               // the newest mark covers the ops up to here (under mark_m)
      std::atomic<unsigned long long> want{ ~0ull }; // a waiter needs a mark at or after this op
      unsigned long long issued = 0;               // ops issued so far (submitter thread only)

      Submitter()
      {
        std::thread([this] { run(); }).detach(); // lives as long as the process
        std::atexit(submitter_at_exit);
      }

      // a mark after the first upto ops (all issued); submitter thread only
      void record_mark(cudaStream_t s, unsigned long long upto)
      {
        std::lock_guard<std::mutex> lk(mark_m);
        const int slot = mark_next;
        if (!mark_ev[slot] && cudaEventCreateWithFlags(&mark_ev[slot], cudaEventDisableTiming) != cudaSuccess)
          mark_ev[slot] = nullptr;
        if (!mark_ev[slot] || cudaEventRecord(mark_ev[slot], s) != cudaSuccess)
          cudaStreamSynchronize(s); // no event: everything issued so far is done, which serves as the mark
        mark_seq[slot] = upto;
        mark_next = (slot + 1) % MARKS;
        marked = upto;
        want = ~0ull; // waiters for later ops register again
        mark_cv.notify_all();
      }

      // takes everything queued at once and issues it without holding the lock
      void run()
      {
        use_device();
        const NoWait no_wait;
        cudaStream_t s = pipeline_stream();
        std::vector<std::function<void(cudaStream_t)>> batch;
        for (;;)
        {
          {
            std::unique_lock<std::mutex> lk(m);
            cv.wait(lk, [&] { return !q.empty(); });
            batch.swap(q);
            busy = true;
          }
          size_t i = 0;
          for (; i < batch.size() && !g_exiting; i++)
          {
            auto &op = batch[i];
            after.store(batch.size() - i - 1, std::memory_order_relaxed);
            op(s);
            const cudaError_t err = cudaGetLastError();
            if (err == cudaErrorCudartUnloading)
              g_exiting = true; // exit already under way (handler not run): stop touching the runtime
            else if (err != cudaSuccess)
              std::fprintf(stderr, "mvcuda pipeline: %s\n", cudaGetErrorString(err));
            op = nullptr; // captured frames released at once
            ++issued;
            if (g_exiting)
              break;
            if (issued >= want.load())
              record_mark(s, issued);
            if (g_unsealed->size() >= 16)
              pin_seal(s);
            if ((issued & 31) == 0)
              pin_reclaim();
          }
          if (g_exiting)
          {
            if (i < batch.size())
              leak(std::vector<std::function<void(cudaStream_t)>>(std::make_move_iterator(batch.begin() + i),
                std::make_move_iterator(batch.end())));
            batch.clear();
            busy = false;
            mark_cv.notify_all();
            continue; // parks in cv.wait; later batches are leaked the same way
          }
          batch.clear();
          pin_seal(s); // the queue may run empty now: no staging buffer waits for a later batch
          busy = false;
        }
      }
    };

    Submitter &submitter()
    {
      static Submitter *s = new Submitter; // never destroyed (static destruction order)
      return *s;
    }

    void submitter_at_exit()
    {
      g_exiting = true;
      Submitter &sb = submitter();
      {
        std::lock_guard<std::mutex> lk(sb.m);
      }
      sb.cv.notify_all();
      {
        std::lock_guard<std::mutex> lk(sb.mark_m);
      }
      sb.mark_cv.notify_all();
#ifndef _WIN32
      // the op in progress finishes while the runtime is still intact; bounded, so exit never hangs
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
      while (sb.busy && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
#endif
    }

    thread_local unsigned long long t_last_seq = 0; // sequence number of this thread's last queued op

    // (in an op on the submitter thread) no other op waits behind the running one
    bool pipe_alone()
    {
      Submitter &sb = submitter();
      if (sb.after.load(std::memory_order_relaxed) != 0)
        return false;
      std::lock_guard<std::mutex> lk(sb.m);
      return sb.q.empty();
    }

    // leased_call on Vulkan: the op that issues the call's work also submits it (records the completion event) when no
    // other op waits for the submitter, so the work starts without the hand-back to the calling thread. With ops waiting
    // the calling thread submits, which keeps the submitter free for them. Environment MVG_VK_OPSUBMIT=0: always the
    // calling thread.
    bool op_submit()
    {
      static const bool r = [] {
        const char *e = std::getenv("MVG_VK_OPSUBMIT");
        return !(e && e[0] == '0');
      }();
      return r;
    }
  }

  void pipe_submit(std::function<void(cudaStream_t)> op)
  {
    Submitter &sb = submitter();
    if (g_exiting)
    {
      leak(std::move(op)); // process exit: never run, never destroyed (see g_exiting)
      return;
    }
    bool was_empty;
    {
      std::lock_guard<std::mutex> lk(sb.m);
      was_empty = sb.q.empty();
      sb.q.push_back(std::move(op));
      t_last_seq = ++sb.queued;
    }
    if (was_empty) // otherwise the submitter is awake or has a wake-up pending
      sb.cv.notify_one();
  }

  void pipe_call(std::function<void(cudaStream_t)> op)
  {
    // the caller waits for its own op only (one signal, no wake-up of other waiters). At process exit an op that has not
    // started is cancelled instead (state 0 -> 3), so the caller returns and the op, which refers to the caller's stack,
    // can never run afterwards; one that has started is waited for.
    struct State
    {
      std::mutex m;
      std::condition_variable cv;
      std::atomic<int> state{ 0 }; // 0 queued, 1 running, 2 done, 3 cancelled
    };
    auto st = std::make_shared<State>();
    pipe_submit([st, &op](cudaStream_t s) {
      int expected = 0;
      if (!st->state.compare_exchange_strong(expected, 1))
        return; // cancelled: the caller has returned
      op(s);
      std::lock_guard<std::mutex> lk(st->m);
      st->state = 2;
      st->cv.notify_one();
    });
    std::unique_lock<std::mutex> lk(st->m);
    while (st->state != 2)
    {
      if (g_exiting)
      {
        int expected = 0;
        if (st->state.compare_exchange_strong(expected, 3))
          return;
      }
      st->cv.wait_for(lk, std::chrono::milliseconds(20));
    }
  }

  void pipe_flush()
  {
    pipe_call([](cudaStream_t s) { cudaStreamSynchronize(s); });
  }

  unsigned long long pipe_last_seq()
  {
    return t_last_seq;
  }

  // an event recorded on the pipeline stream after op seq (and maybe later ones); nullptr: nothing to wait for
  cudaEvent_t mark_after(unsigned long long seq)
  {
    if (seq == 0)
      return nullptr;
    Submitter &sb = submitter();
    std::unique_lock<std::mutex> lk(sb.mark_m);
    while (sb.marked < seq)
    {
      if (g_exiting)
        return nullptr; // process exit: no more marks (see g_exiting)
      unsigned long long w = sb.want.load();
      while (seq < w && !sb.want.compare_exchange_weak(w, seq))
        ;
      // wakes the submitter if it is idle; queued after seq, so the submitter passes seq before it runs out of work
      lk.unlock();
      pipe_submit([](cudaStream_t) {});
      lk.lock();
      sb.mark_cv.wait(lk, [&] { return sb.marked >= seq || sb.want.load() == ~0ull || g_exiting.load(); });
    }
    // the earliest mark at or after seq (a slot recorded again later only makes the wait longer, never wrong)
    int best = -1;
    for (int i = 0; i < Submitter::MARKS; i++)
      if (sb.mark_seq[i] >= seq && (best < 0 || sb.mark_seq[i] < sb.mark_seq[best]))
        best = i;
    return best >= 0 ? sb.mark_ev[best] : nullptr;
  }

  void mark_request(unsigned long long seq)
  {
    Submitter &sb = submitter();
    unsigned long long w = sb.want.load();
    while (seq < w && !sb.want.compare_exchange_weak(w, seq))
      ;
  }

  cudaEvent_t mark_in_op(unsigned long long seq, cudaStream_t s)
  {
    if (seq == 0)
      return nullptr;
    Submitter &sb = submitter();
    {
      std::lock_guard<std::mutex> lk(sb.mark_m);
      int best = -1;
      for (int i = 0; i < Submitter::MARKS; i++)
        if (sb.mark_seq[i] >= seq && (best < 0 || sb.mark_seq[i] < sb.mark_seq[best]))
          best = i;
      if (best >= 0)
        return sb.mark_ev[best];
    }
    // no mark yet: one at the current position (after every op issued so far, which includes seq)
    sb.record_mark(s, sb.issued);
    std::lock_guard<std::mutex> lk(sb.mark_m);
    return sb.mark_ev[(sb.mark_next + Submitter::MARKS - 1) % Submitter::MARKS];
  }

  int order_frames_in_op(const DevFrame *const *frames, int count, cudaStream_t st, bool check_only)
  {
    Submitter &sb = submitter();
    unsigned long long seq = 0;
    for (int i = 0; i < count; i++)
      if (!frames[i]->up_done && frames[i]->seq > seq)
        seq = frames[i]->seq;
    // the op that made a frame is queued but not issued yet: st can not be ordered after it now
    if (seq > sb.issued)
      return 0;
    if (check_only)
      return 1;
    for (int i = 0; i < count; i++)
      if (frames[i]->up_done && cudaStreamWaitEvent(st, frames[i]->up_done, 0) != cudaSuccess)
        return -2;
    cudaEvent_t e = mark_in_op(seq, pipeline_stream());
    return (e && cudaStreamWaitEvent(st, e, 0) != cudaSuccess) ? -2 : 1;
  }

  cudaStream_t copy_stream()
  {
    static cudaStream_t s = [] {
      cudaStream_t st = nullptr;
      if (!use_device() || cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess)
        st = pipeline_stream();
      return st;
    }();
    return s;
  }

  cudaStream_t pipeline_stream()
  {
    static cudaStream_t s = [] {
      cudaStream_t st = nullptr;
      if (!use_device() || cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess)
        st = nullptr; // legacy default stream: still ordered
      return st;
    }();
    return s;
  }

  void *pipe_alloc(size_t bytes)
  {
    {
      PipePool &pp = pipe_pool();
      std::lock_guard<std::mutex> lk(pp.m);
      auto it = pp.free.find(bytes);
      if (it != pp.free.end())
      {
        void *p = it->second;
        pp.free.erase(it);
        return p;
      }
    }
    return new_buffer(bytes);
  }

  void *pipe_scratch(int id, size_t bytes)
  {
    static std::mutex m;
    static void *buf[SCRATCH_COUNT] = {};
    static size_t size[SCRATCH_COUNT] = {};
    if (id < 0 || id >= SCRATCH_COUNT)
      return nullptr;
    std::lock_guard<std::mutex> lk(m);
    if (!buf[id])
    {
      void *p = nullptr;
      if (!use_device() || !(p = new_buffer(bytes)) || cudaMemset(p, 0, bytes) != cudaSuccess
        || cudaDeviceSynchronize() != cudaSuccess)
      {
        cudaGetLastError();
        if (p)
          cudaFree(p);
        return nullptr;
      }
      buf[id] = p;
      size[id] = bytes;
    }
    return size[id] >= bytes ? buf[id] : nullptr;
  }

  void pipe_free(void *p, size_t bytes)
  {
    if (!p)
      return;
    PipePool &pp = pipe_pool();
      std::lock_guard<std::mutex> lk(pp.m);
    pp.free.emplace(bytes, p);
  }

  int leased_call(const DevFrame *const *frames, int count, const std::function<int(cudaStream_t)> &issue,
    const std::function<void()> &before_wait)
  {
    StreamLease lease;
    const cudaStream_t st = lease.s;
    int rc = 0;
    // uploaded frames: their own copy event; frames made by pipeline ops: a mark after the latest of those ops
    unsigned long long seq = 0;
    for (int i = 0; i < count; i++)
      if (!frames[i]->up_done && frames[i]->seq > seq)
        seq = frames[i]->seq;
    if (seq)
      mark_request(seq);
    cudaEvent_t done = nullptr;
    int in_op = 0; // the completion event: 1 recorded (by the op or below), -1 not recorded (failed), 0 not yet
    pipe_call([&](cudaStream_t ps) {
      for (int i = 0; i < count && rc == 0; i++)
        if (frames[i]->up_done && cudaStreamWaitEvent(st, frames[i]->up_done, 0) != cudaSuccess)
          rc = -2;
      cudaEvent_t e = rc == 0 ? mark_in_op(seq, ps) : nullptr;
      if (rc == 0)
        rc = (e && cudaStreamWaitEvent(st, e, 0) != cudaSuccess) ? -2 : issue(st);
      if (rc == 0 && op_submit() && pipe_alone())
      {
        done = event_get();
        in_op = done && cudaEventRecord(done, st) == cudaSuccess ? 1 : -1;
      }
    });
    // the host waits for this stream only (blocking-sync event: the thread sleeps)
    bool ok;
    if (!in_op)
    {
      done = rc == 0 ? event_get() : nullptr;
      in_op = done && cudaEventRecord(done, st) == cudaSuccess ? 1 : -1;
    }
    if (in_op == 1 && before_wait)
      before_wait();
    ok = in_op == 1 && cudaEventSynchronize(done) == cudaSuccess;
    if (!ok)
    {
      if (rc == 0)
        std::fprintf(stderr, "mvcuda: leased call failed: %s\n", cudaGetErrorString(cudaGetLastError()));
      cudaStreamSynchronize(st); // the caller releases the buffers st used
      cudaGetLastError();
      if (rc == 0)
        rc = -2;
    }
    event_put(done);
    if (rc && g_wanted.exchange(false))
      make_room(1); // the caller's next try has more
    return rc;
  }

  DevFrame::~DevFrame()
  {
    event_put(up_done);
    if (upload)
      up_free(plane[0], bytes);
    else
      pipe_free(plane[0], bytes); // one buffer for all planes
  }

  bool valid_any_format(const MvCudaFrameFormat &f) { return valid_format(f) || valid_foreign_format(f); }

  // size (in samples, packed formats: pixels) and bytes per row of plane p
  static void plane_size(const MvCudaFrameFormat &f, int p, int &w, int &h, size_t &pitch)
  {
    const bool chroma = p == 1 || p == 2; // (plane 3 is alpha: full size)
    w = chroma ? f.width / f.x_ratio_uv : f.width;
    h = chroma ? f.height / f.y_ratio_uv : f.height;
    pitch = (size_t)w * f.bytes_per_sample * std::max(1, MVCUDA_FMT_PER_PIXEL(f.bits_per_sample));
  }

  // one buffer, planes at 256-byte aligned offsets: a frame moves in one copy
  void frame_layout(const MvCudaFrameFormat &f, size_t off[4], size_t *total)
  {
    size_t o = 0;
    for (int p = 0; p < f.planes; p++)
    {
      int w, h;
      size_t pitch;
      plane_size(f, p, w, h, pitch);
      off[p] = o;
      o += (pitch * (size_t)h + 255) & ~(size_t)255;
    }
    *total = o;
  }

  std::shared_ptr<DevFrame> frame_alloc(const MvCudaFrameFormat &f, bool upload)
  {
    if (!valid_any_format(f) || !use_device())
      return nullptr;
    auto fr = std::make_shared<DevFrame>();
    fr->f = f;
    size_t off[4] = {}, total = 0;
    frame_layout(f, off, &total);
    for (int p = 0; p < f.planes; p++)
      plane_size(f, p, fr->w[p], fr->h[p], fr->pitch[p]);
    unsigned char *base = (unsigned char *)(upload ? up_alloc(total) : pipe_alloc(total));
    if (!base)
      return nullptr;
    fr->bytes = total;
    fr->upload = upload;
    for (int p = 0; p < f.planes; p++)
      fr->plane[p] = base + off[p];
    return fr;
  }

  namespace
  {
    size_t allowance() { return std::min(budget(), g_pressed); } // what the registry may hold (under g_mutex)

    // evicts the least recently used frames while the registry holds more than cap bytes, never the last one put. The
    // caller holds g_mutex, and calls drop_extras with the frames after it let go of it
    void evict_to(size_t cap, std::vector<std::shared_ptr<DevFrame>> &evicted)
    {
      const size_t whole = allowance();
      while (g_bytes > cap && g_lru.size() > 1)
      {
        // Frames nobody has read yet wait for their reader (behind a thread pool for many frames): the oldest frame that
        // was read goes first, unread ones only when they hold more than half of the budget or nothing else is left
        auto lv = std::prev(g_lru.end());
        if (g_unread_bytes <= whole / 2)
          for (auto l = lv; l != g_lru.begin(); --l)
          {
            const auto s = g_frames.find(*l);
            if (s == g_frames.end() || s->second.read)
            {
              lv = l;
              break;
            }
          }
        const unsigned long long victim = *lv;
        auto it = g_frames.find(victim);
        if (it != g_frames.end())
        {
          if (!it->second.read)
            g_unread_bytes -= it->second.fr->bytes;
          g_bytes -= it->second.fr->bytes + it->second.fr->extra_acct;
          it->second.fr->extra_acct = 0;
          if (it->second.fr->refs > 0)
            g_ref_bytes += it->second.fr->bytes;
          ghost_add(victim, it->second.used_at, it->second.key);
          auto lt = g_latest->find(it->second.key);
          if (lt != g_latest->end() && lt->second == victim)
            g_latest->erase(lt);
          if (it->second.ukey)
          {
            auto kt = g_keyed->find(it->second.ukey);
            if (kt != g_keyed->end() && kt->second == victim)
              g_keyed->erase(kt);
          }
          evicted.push_back(it->second.fr);
          g_frames.erase(it); // the memory goes back to the pool when the last holder lets go
        }
        g_lru.erase(lv);
        g_stats.evictions++;
      }
    }

    // An evicted frame can stay reachable (the holds of the thread that made it, pins, readers in flight), but the data
    // kept with it (super pyramids, sub-pel planes: several times the picture) leaves the budget with it: drop it now,
    // a later reader makes it again. Readers in flight hold their own references.
    void drop_extras(const std::vector<std::shared_ptr<DevFrame>> &evicted)
    {
      for (const auto &e : evicted)
      {
        std::lock_guard<std::mutex> lk(e->extra_m);
        e->supers.clear();
        e->subpel.reset();
      }
    }
  }

  NoWait::NoWait() { t_no_wait++; }
  NoWait::~NoWait() { t_no_wait--; }

  bool make_room(int round)
  {
    if (round > 0)
    {
      std::vector<std::shared_ptr<DevFrame>> evicted;
      {
        std::lock_guard<std::mutex> lk(g_mutex);
        evict_to(g_bytes - g_bytes / 8 - 1, evicted); // (at least one frame)
        g_pressed = std::max(g_bytes, 16 * g_max_frame_bytes.load()); // (a registry of almost nothing makes every frame again)
      }
      if (evicted.empty())
        return false;
      drop_extras(evicted);
    }
    // The free pipeline buffers may still be used by ops queued before they were freed: taken first, given back after
    // those ops. The flush also frees the upload buffers whose readers have run.
    std::unordered_multimap<size_t, void *> pipe;
    std::multimap<size_t, void *> up;
    {
      std::lock_guard<std::mutex> lk(pipe_pool().m);
      pipe.swap(pipe_pool().free);
    }
    pipe_call([](cudaStream_t s) {
      pin_seal(s);
      cudaStreamSynchronize(s);
      pin_reclaim();
    });
    if (g_exiting)
      return false;
    {
      std::lock_guard<std::mutex> lk(g_up_mutex);
      up.swap(*g_up);
    }
    for (const auto &e : pipe)
      cudaFree(e.second);
    for (const auto &e : up)
      cudaFree(e.second);
    pool_trim();
    return true;
  }

  void *new_buffer(size_t bytes)
  {
    void *p = nullptr;
    // the error is not left for the thread's next cudaGetLastError
    const auto failed = [&] {
      const cudaError_t e = cudaMalloc(&p, bytes);
      if (e == cudaErrorMemoryAllocation && cudaPeekAtLastError() == e)
        cudaGetLastError();
      return e == cudaErrorMemoryAllocation;
    };
    if (!failed())
      return p; // (null after another error, a lost device for example)
    g_short = bytes;
    size_t free_b = 0, total_b = 0;
    if (t_no_wait)
    {
      pool_trim();
      if (!failed())
        return p;
      g_wanted = true;
    }
    else if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || bytes <= total_b) // (else no room would be enough)
      for (int round = 0; round < 64 && make_room(round); round++)
        if (!failed())
          return p;
    g_short = bytes; // (not that of another thread)
    return nullptr;
  }

  void frame_put(const std::shared_ptr<DevFrame> &fr, unsigned long long producer, int frame, MvCudaTokenHeader &out)
  {
    const unsigned long long token = g_next_token.fetch_add(1);
    fr->seq = pipe_last_seq(); // the op just queued by this thread writes the frame
    fr->token = token;
    Held &hold = t_held[t_held_pos++ % HOLDS];
    hold.token = token;
    hold.fr = fr;
    std::vector<std::shared_ptr<DevFrame>> evicted;
    {
      std::lock_guard<std::mutex> lk(g_mutex);
      g_lru.push_front(token);
      g_put_bytes += fr->bytes;
      const unsigned long long key = frame_key(producer, frame);
      g_frames[token] = Slot{ fr, g_lru.begin(), g_put_bytes, key, 0, false };
      g_unread_bytes += fr->bytes;
      if (key)
        (*g_latest)[key] = token;
      g_bytes += fr->bytes;
      budget_on_put(fr->bytes);
      if (g_pressed != SIZE_MAX && (g_pressed += fr->bytes / 256) >= budget())
        g_pressed = SIZE_MAX;
      // evict the least recently used frames over the budget, never the one just added. Referenced frames that were
      // evicted still take their part of it, but not all: a chain that kept nothing would make every frame again
      const size_t whole = allowance(), cap = std::max(whole / 4, whole - std::min(whole, g_ref_bytes));
      evict_to(cap, evicted);
    }
    drop_extras(evicted);
    std::memset(&out, 0, sizeof(out));
    out.magic = MVCUDA_TOKEN_MAGIC;
    out.layout = MVCUDA_TOKEN_LAYOUT;
    out.device = current_device();
    out.token = token;
    out.producer = producer;
    out.frame = frame;
    out.format = fr->f;
  }

  namespace
  {
    void mark_read(Slot &s) // under g_mutex
    {
      if (!s.read)
      {
        s.read = true;
        g_unread_bytes -= s.fr->bytes;
      }
    }
  }

  std::shared_ptr<DevFrame> frame_get(unsigned long long token)
  {
    std::lock_guard<std::mutex> lk(g_mutex);
    auto it = g_frames.find(token);
    if (it == g_frames.end())
    {
      auto pin = g_pins.find(token);
      if (pin != g_pins.end())
        return pin->second.fr; // evicted, but pinned by a consumer
      for (const Held &h : t_held)
        if (h.token == token)
          return h.fr; // evicted, but made by this thread a moment ago
      // evicted: a newer token of the same (producer, frame) serves as well
      auto gh = g_ghost->find(token);
      if (gh != g_ghost->end() && gh->second.key)
      {
        auto lt = g_latest->find(gh->second.key);
        if (lt != g_latest->end())
        {
          auto nw = g_frames.find(lt->second);
          if (nw != g_frames.end())
          {
            g_lru.splice(g_lru.begin(), g_lru, nw->second.lru);
            nw->second.used_at = g_put_bytes;
            mark_read(nw->second);
            g_stats.redirects++;
            return nw->second.fr;
          }
        }
      }
      g_stats.lookups_gone++;
      if (t_regen_depth == 0) // a consumer's own lookup, not one of a regeneration cascade
        budget_on_miss(token);
      return nullptr;
    }
    g_lru.splice(g_lru.begin(), g_lru, it->second.lru);
    if (t_regen_depth == 0 && it->second.read)
      budget_on_hit(g_put_bytes - it->second.used_at);
    it->second.used_at = g_put_bytes;
    mark_read(it->second);
    return it->second.fr;
  }

  void frame_account_extra(DevFrame &fr, size_t bytes)
  {
    std::lock_guard<std::mutex> lk(g_mutex);
    auto it = g_frames.find(fr.token);
    if (it == g_frames.end() || it->second.fr.get() != &fr)
      return; // evicted already: the extra data lives as long as the holders of the frame
    fr.extra_acct += bytes;
    g_bytes += bytes; // the next frame_put evicts over the budget
    g_put_bytes += bytes;
  }
}

namespace
{
  // one row from the staging buffer into the caller's frame with non-temporal stores: the frame's lines are not read
  // into the cache before they are overwritten, which saves a third of the memory traffic of the copy (the frame is
  // larger than the caches, so its consumer reads it from memory either way). Same bytes as memcpy.
  inline void copy_row_stream(unsigned char *d, const unsigned char *s, size_t n)
  {
#if defined(_M_X64) || defined(__x86_64__) || defined(__SSE2__)
    size_t head = (16 - ((uintptr_t)d & 15)) & 15;
    if (head > n)
      head = n;
    std::memcpy(d, s, head);
    d += head;
    s += head;
    n -= head;
    for (; n >= 64; n -= 64, d += 64, s += 64)
    {
      const __m128i a0 = _mm_loadu_si128((const __m128i *)s), a1 = _mm_loadu_si128((const __m128i *)(s + 16));
      const __m128i a2 = _mm_loadu_si128((const __m128i *)(s + 32)), a3 = _mm_loadu_si128((const __m128i *)(s + 48));
      _mm_stream_si128((__m128i *)d, a0);
      _mm_stream_si128((__m128i *)(d + 16), a1);
      _mm_stream_si128((__m128i *)(d + 32), a2);
      _mm_stream_si128((__m128i *)(d + 48), a3);
    }
#endif
    std::memcpy(d, s, n);
  }

  // host <-> device copy of all planes through one pinned staging buffer, issued by the pipeline submitter. Upload: the
  // copy is queued in submission order (after the queued work that may still use the frame's buffer, before the work
  // queued later), no host wait; the staging buffer returns to its pool once the copy has run. Download: queued, then the
  // host waits for that copy (and the work queued before it). Without pinned memory: pageable copies, waited for.
  int copy_planes(mvc::DevFrame &fr, const void *const host_src[3], void *const host_dst[3], const int pitch_bytes[3])
  {
    const bool up = host_src != nullptr;
    struct Planes
    {
      void *dev[4];
      size_t pitch[4], h[4], off[4]; // off: offset in the frame buffer (frame_alloc), also in the staging buffer
      int n;
    } pl = {};
    pl.n = fr.f.planes;
    for (int p = 0; p < pl.n; p++)
    {
      pl.dev[p] = fr.plane[p];
      pl.pitch[p] = fr.pitch[p];
      pl.h[p] = (size_t)fr.h[p];
      pl.off[p] = (size_t)((unsigned char *)fr.plane[p] - (unsigned char *)fr.plane[0]);
    }
    void *const base = fr.plane[0];
    unsigned char *pin = (unsigned char *)mvc::pin_alloc(fr.bytes);
    if (!pin)
    {
      bool ok = true;
      mvc::pipe_call([&](cudaStream_t s) {
        for (int p = 0; p < pl.n && ok; p++)
          ok = (up ? cudaMemcpy2DAsync(pl.dev[p], pl.pitch[p], host_src[p], pitch_bytes[p], pl.pitch[p], pl.h[p], cudaMemcpyHostToDevice, s)
                   : cudaMemcpy2DAsync(host_dst[p], pitch_bytes[p], pl.dev[p], pl.pitch[p], pl.pitch[p], pl.h[p], cudaMemcpyDeviceToHost, s))
            == cudaSuccess;
        ok = cudaStreamSynchronize(s) == cudaSuccess && ok;
      });
      return ok ? 0 : -2;
    }
    const size_t total = fr.bytes;
    if (up)
    {
      for (int p = 0; p < pl.n; p++)
      {
        const unsigned char *s = (const unsigned char *)host_src[p];
        for (size_t y = 0; y < pl.h[p]; y++)
          std::memcpy(pin + pl.off[p] + y * pl.pitch[p], s + y * pitch_bytes[p], pl.pitch[p]);
      }
      if (fr.upload && mvc::up_copy(base, pin, total, &fr.up_done)) // the whole frame buffer, alignment gaps included
        return 0;
      mvc::pipe_submit([base, pin, total](cudaStream_t s) {
        cudaMemcpyAsync(base, pin, total, cudaMemcpyHostToDevice, s);
        mvc::pin_release_after(pin, total, s);
      });
      return 0;
    }
    // the copy runs on its own stream (a copy between the pipeline kernels costs an engine switch); the host waits for
    // this copy only
    // the copy waits for the op that made the frame only (mvc::mark_after), not for everything queued since
    cudaEvent_t after = mvc::event_get();
    bool ok = after != nullptr;
    if (ok)
    {
      const cudaStream_t cs = mvc::copy_stream();
      cudaEvent_t made = mvc::mark_after(fr.seq);
      ok = (!made || cudaStreamWaitEvent(cs, made, 0) == cudaSuccess)
        && cudaMemcpyAsync(pin, base, total, cudaMemcpyDeviceToHost, cs) == cudaSuccess && cudaEventRecord(after, cs) == cudaSuccess;
    }
    ok = ok && cudaEventSynchronize(after) == cudaSuccess;
    if (ok)
    {
      for (int p = 0; p < pl.n; p++)
      {
        unsigned char *d = (unsigned char *)host_dst[p];
        for (size_t y = 0; y < pl.h[p]; y++)
          copy_row_stream(d + y * pitch_bytes[p], pin + pl.off[p] + y * pl.pitch[p], pl.pitch[p]);
      }
#if defined(_M_X64) || defined(__x86_64__) || defined(__SSE2__)
      _mm_sfence(); // the streamed stores are globally visible before the frame is handed on
#endif
    }
    else
      cudaGetLastError();
    mvc::event_put(after);
    mvc::pin_free(pin, fr.bytes);
    return ok ? 0 : -2;
  }
}

namespace mvc
{
  // small host array (e.g. per-block tables) to pipeline memory, queued like a frame upload (no host wait)
  void *pipe_upload(const void *host, size_t bytes)
  {
    void *d = up_alloc(bytes);
    if (!d)
      return nullptr;
    if (void *pin = pin_alloc(bytes))
    {
      std::memcpy(pin, host, bytes);
      if (up_copy(d, pin, bytes))
        return d;
      pipe_submit([d, pin, bytes](cudaStream_t s) {
        cudaMemcpyAsync(d, pin, bytes, cudaMemcpyHostToDevice, s);
        pin_release_after(pin, bytes, s);
      });
      return d;
    }
    bool ok = true;
    pipe_call([&](cudaStream_t s) { ok = cudaMemcpyAsync(d, host, bytes, cudaMemcpyHostToDevice, s) == cudaSuccess && cudaStreamSynchronize(s) == cudaSuccess; });
    if (!ok)
    {
      cudaGetLastError();
      up_free(d, bytes);
      return nullptr;
    }
    return d;
  }
}
extern "C" int mvcuda_frame_upload(const MvCudaFrameFormat *f, const void *const src[3], const int src_pitch_bytes[3],
  unsigned long long producer, int frame, MvCudaTokenHeader *out)
{
  if (!f || !src || !src_pitch_bytes || !out)
    return -4;
  if (!mvc::use_device())
    return -1;
  auto fr = mvc::frame_alloc(*f, true);
  if (!fr)
    return -4;
  for (int p = 0; p < f->planes; p++)
    if (!src[p] || src_pitch_bytes[p] < (int)fr->pitch[p])
      return -4;
  const int rc = copy_planes(*fr, src, nullptr, src_pitch_bytes);
  if (rc)
    return rc;
  mvc::frame_put(fr, producer, frame, *out);
  std::lock_guard<std::mutex> lk(mvc::g_mutex);
  mvc::g_stats.uploads++;
  return 0;
}

extern "C" int mvcuda_frame_upload_keyed(const MvCudaFrameFormat *f, const void *const src[3], const int src_pitch_bytes[3],
  unsigned long long key, MvCudaTokenHeader *out)
{
  if (!f || !src || !src_pitch_bytes || !out)
    return -4;
  if (!mvc::use_device())
    return -1;
  std::optional<mvc::Uploading> mine;
  if (key)
  {
    std::unique_lock<std::mutex> lk(mvc::g_mutex);
    mvc::g_uploading_cv->wait(lk, [&] {
      return std::find(mvc::g_uploading->begin(), mvc::g_uploading->end(), key) == mvc::g_uploading->end(); });
    auto kt = mvc::g_keyed->find(key);
    auto it = kt != mvc::g_keyed->end() ? mvc::g_frames.find(kt->second) : mvc::g_frames.end();
    if (it != mvc::g_frames.end())
    {
      const MvCudaFrameFormat &g = it->second.fr->f;
      // a luma-only request is also served by the full picture held under the key (its plane 0 is that luma): the
      // searches on a chroma=false super read plane 0 only (super_fits takes 3-plane frames), while MDegrain and the
      // other chroma readers of the same super ask for all three planes. The header then names the frame as it is.
      const bool luma_of_full = f->planes == 1 && g.planes == 3;
      if (g.width == f->width && g.height == f->height && (g.planes == f->planes || luma_of_full)
        && g.bytes_per_sample == f->bytes_per_sample && g.bits_per_sample == f->bits_per_sample
        && (f->planes == 1 || (g.x_ratio_uv == f->x_ratio_uv && g.y_ratio_uv == f->y_ratio_uv)))
      {
        // a hit counts as a use of the frame (LRU order, budget growth) and stays reachable for this thread
        mvc::g_lru.splice(mvc::g_lru.begin(), mvc::g_lru, it->second.lru);
        if (mvc::t_regen_depth == 0 && it->second.read)
          mvc::budget_on_hit(mvc::g_put_bytes - it->second.used_at);
        it->second.used_at = mvc::g_put_bytes;
        mvc::mark_read(it->second);
        mvc::Held &hold = mvc::t_held[mvc::t_held_pos++ % mvc::HOLDS];
        hold.token = kt->second;
        hold.fr = it->second.fr;
        std::memset(out, 0, sizeof(*out));
        out->magic = MVCUDA_TOKEN_MAGIC;
        out->layout = MVCUDA_TOKEN_LAYOUT;
        out->device = mvc::current_device();
        out->token = kt->second;
        out->format = g;
        mvc::g_stats.upload_hits++;
        return 0;
      }
    }
    mine.emplace(key);
  }
  const int rc = mvcuda_frame_upload(f, src, src_pitch_bytes, 0, 0, out);
  if (rc == 0 && key)
  {
    std::lock_guard<std::mutex> lk(mvc::g_mutex);
    auto it = mvc::g_frames.find(out->token);
    if (it != mvc::g_frames.end())
    {
      it->second.ukey = key;
      (*mvc::g_keyed)[key] = out->token;
    }
  }
  return rc;
}

namespace mvc
{
  void keyed_clear()
  {
    std::lock_guard<std::mutex> lk(g_mutex);
    g_keyed->clear();
    for (auto &f : g_frames)
      f.second.ukey = 0;
  }

  std::shared_ptr<DevFrame> upload_picture(const MvCudaSuperParams &p, int esize, const void *const src[3], const int pitch[3])
  {
    const MvCudaFrameFormat f = super_format(p, esize);
    MvCudaTokenHeader h;
    if (mvcuda_frame_upload(&f, src, pitch, 0, 0, &h) != 0)
      return nullptr;
    return frame_get(h.token); // reachable for this thread even when already evicted (t_held)
  }
}

extern "C" int mvcuda_frame_download(unsigned long long token, void *const dst[3], const int dst_pitch_bytes[3])
{
  if (!dst || !dst_pitch_bytes)
    return -4;
  if (!mvc::use_device())
    return -1;
  auto fr = mvc::frame_get(token);
  if (!fr)
    return MVCUDA_TOKEN_GONE;
  for (int p = 0; p < fr->f.planes; p++)
    if (!dst[p] || dst_pitch_bytes[p] < (int)fr->pitch[p])
      return -4;
  const int rc = copy_planes(*fr, nullptr, dst, dst_pitch_bytes);
  if (rc == 0)
  {
    std::lock_guard<std::mutex> lk(mvc::g_mutex);
    mvc::g_stats.downloads++;
  }
  return rc;
}

extern "C" int mvcuda_token_abi()
{
  return MVCUDA_TOKEN_ABI;
}

extern "C" int mvcuda_frame_download_checked(unsigned long long token, const MvCudaFrameFormat *expect, void *const dst[3],
  const int dst_pitch_bytes[3])
{
  if (!expect)
    return -4;
  if (!mvc::use_device())
    return -1;
  auto fr = mvc::frame_get(token);
  if (!fr)
    return MVCUDA_TOKEN_GONE;
  const MvCudaFrameFormat &f = fr->f;
  if (f.width != expect->width || f.height != expect->height || f.planes != expect->planes
    || f.bytes_per_sample != expect->bytes_per_sample || f.bits_per_sample != expect->bits_per_sample
    || (f.planes >= 3 && (f.x_ratio_uv != expect->x_ratio_uv || f.y_ratio_uv != expect->y_ratio_uv)))
    return -4;
  return mvcuda_frame_download(token, dst, dst_pitch_bytes);
}

namespace mvc
{
  int frame_run(const unsigned long long *in_tokens, int n_in, const MvCudaFrameFormat *out_fmt, unsigned long long producer,
    int frame, const std::function<int(cudaStream_t, const DevFrame *const *, const DevFrame *)> &fn, MvCudaTokenHeader *out)
  {
    if (n_in < 0 || n_in > MVCUDA_FRAME_RUN_MAX || (n_in > 0 && !in_tokens) || (out_fmt && !out))
      return -4;
    if (!use_device())
      return -1;
    // the inputs stay alive (and their buffers out of the pools) until the leased stream has finished
    std::shared_ptr<DevFrame> in[MVCUDA_FRAME_RUN_MAX];
    const DevFrame *raw[MVCUDA_FRAME_RUN_MAX] = {};
    for (int i = 0; i < n_in; i++)
    {
      in[i] = frame_get(in_tokens[i]);
      if (!in[i])
        return MVCUDA_TOKEN_GONE;
      raw[i] = in[i].get();
    }
    // the output from the upload pool: no queued pipeline work uses its buffer, so another stream may write it
    std::shared_ptr<DevFrame> dst;
    if (out_fmt && !(dst = frame_alloc(*out_fmt, true)))
      return -4;
    bool ran = false; // false: the op was cancelled at process exit and fn never ran
    int rc = leased_call(raw, n_in, [&](cudaStream_t st) {
      ran = true;
      return fn(st, raw, dst.get());
    });
    if (rc == 0 && !ran)
      rc = -2;
    if (rc != 0)
      return rc;
    if (dst)
      frame_put(dst, producer, frame, *out); // fn's work has finished (leased_call waited for the stream)
    return 0;
  }
}

extern "C" int mvcuda_frame_run(const unsigned long long *in_tokens, int n_in, const MvCudaFrameFormat *out_fmt,
  unsigned long long producer, int frame, MvCudaRunFn fn, void *user, MvCudaTokenHeader *out)
{
  if (!fn)
    return -4;
  return mvc::frame_run(in_tokens, n_in, out_fmt, producer, frame,
    [&](cudaStream_t st, const mvc::DevFrame *const *in, const mvc::DevFrame *dst) {
      const void *planes[MVCUDA_FRAME_RUN_MAX * 3] = {};
      int pitch[MVCUDA_FRAME_RUN_MAX * 3] = {};
      MvCudaFrameFormat fmts[MVCUDA_FRAME_RUN_MAX] = {};
      void *out_planes[3] = {};
      int out_pitch[3] = {};
      // (three planes per frame: the alpha plane of a frame of another plugin is not passed on)
      for (int i = 0; i < n_in; i++)
      {
        fmts[i] = in[i]->f;
        for (int p = 0; p < std::min(3, fmts[i].planes); p++)
        {
          planes[i * 3 + p] = in[i]->plane[p];
          pitch[i * 3 + p] = (int)in[i]->pitch[p];
        }
      }
      for (int p = 0; dst && p < std::min(3, dst->f.planes); p++)
      {
        out_planes[p] = dst->plane[p];
        out_pitch[p] = (int)dst->pitch[p];
      }
      return fn(user, st, n_in, planes, pitch, fmts, out_planes, out_pitch);
    }, out);
}

extern "C" unsigned long long mvcuda_producer_register(MvCudaRegenFn fn, void *user)
{
  if (!fn)
    return 0;
  const unsigned long long id = mvc::g_next_producer.fetch_add(1);
  std::lock_guard<std::mutex> lk(mvc::g_prod_mutex);
  mvc::g_producers[id] = mvc::Producer{ fn, user, 0 };
  return id;
}

extern "C" void mvcuda_producer_environment(unsigned long long producer, unsigned long long environment)
{
  std::lock_guard<std::mutex> lk(mvc::g_prod_mutex);
  auto it = mvc::g_producers.find(producer);
  if (it != mvc::g_producers.end())
    it->second.environment = environment;
}

extern "C" void mvcuda_producer_unregister(unsigned long long producer)
{
  std::unique_lock<std::mutex> lk(mvc::g_prod_mutex);
  mvc::g_producers.erase(producer);
  // wait for regenerations already running on other threads (not for one this thread is inside: it would wait for itself)
  bool inside = false;
  for (unsigned long long p : mvc::t_regen_producers)
    inside = inside || p == producer;
  if (!inside)
    mvc::g_prod_cv.wait(lk, [&] { return mvc::g_prod_running.find(producer) == mvc::g_prod_running.end(); });
  lk.unlock();
  mvc::keyed_clear(); // the clips this filter read may go now: no upload key outlives them (producer 0: only this)
}

extern "C" int mvcuda_token_regenerate(unsigned long long producer, int frame, void *env, MvCudaTokenHeader *out)
{
  return mvcuda_token_remake(producer, frame, env, 0, out);
}

extern "C" int mvcuda_token_remake(unsigned long long producer, int frame, void *env, unsigned long long environment,
  MvCudaTokenHeader *out)
{
  if (!out)
    return -4;
  mvc::Producer pr;
  {
    std::lock_guard<std::mutex> lk(mvc::g_prod_mutex);
    auto it = mvc::g_producers.find(producer);
    if (it == mvc::g_producers.end())
      return -7;
    pr = it->second;
    // with the environment of another script the producer would reach that script's filters (and a host that feeds one
    // script from another may be waiting for this very call)
    if (environment && pr.environment && environment != pr.environment)
      return MVCUDA_TOKEN_FOREIGN;
    mvc::g_prod_running[producer]++;
  }
  // called outside the lock: the producer makes the frame through the normal upload / kernel paths. The running count
  // keeps mvcuda_producer_unregister (the filter's destructor) waiting until the call has returned. The guard restores
  // the counters on every way out: a C++ exception from the callback (e.g. a host filter error while the producer
  // fetches its input) must not leave the count raised (the destructor would wait forever) nor cross this C interface,
  // so it becomes an error return (-2, the producer could not make the frame).
  int rc = -2;
  {
    struct Running
    {
      unsigned long long producer;
      bool on_thread; // t_regen_depth / t_regen_producers raised
      ~Running()
      {
        if (on_thread)
        {
          mvc::t_regen_producers.pop_back();
          mvc::t_regen_depth--;
        }
        std::lock_guard<std::mutex> lk(mvc::g_prod_mutex);
        auto it = mvc::g_prod_running.find(producer);
        if (it != mvc::g_prod_running.end() && --it->second == 0)
        {
          mvc::g_prod_running.erase(it);
          mvc::g_prod_cv.notify_all();
        }
      }
    } running{ producer, false };
    try
    {
      mvc::t_regen_producers.push_back(producer);
      mvc::t_regen_depth++; // lookups inside a regeneration do not count for the budget (budget_on_miss)
      running.on_thread = true;
      rc = pr.fn(pr.user, frame, env, out);
    }
    catch (...)
    {
      rc = -2;
    }
  }
  if (rc == 0)
  {
    std::lock_guard<std::mutex> lk(mvc::g_mutex);
    mvc::g_stats.regenerations++;
  }
  return rc;
}

extern "C" int mvcuda_token_pin(unsigned long long token)
{
  auto fr = mvc::frame_get(token);
  if (!fr)
    return MVCUDA_TOKEN_GONE;
  std::lock_guard<std::mutex> lk(mvc::g_mutex);
  mvc::Pin &p = mvc::g_pins[token];
  if (!p.fr)
    p.fr = fr;
  p.count++;
  return 0;
}

extern "C" void mvcuda_token_unpin(unsigned long long token)
{
  std::shared_ptr<mvc::DevFrame> last; // (its buffer is given back outside the lock)
  std::lock_guard<std::mutex> lk(mvc::g_mutex);
  auto it = mvc::g_pins.find(token);
  if (it == mvc::g_pins.end() || it->second.count <= 0)
    return;
  if (--it->second.count == 0 && it->second.refs == 0)
  {
    last = std::move(it->second.fr);
    mvc::g_pins.erase(it);
  }
}

namespace
{
  // (under g_mutex) in the registry, so that its bytes are in g_bytes
  bool registered(const mvc::DevFrame &fr)
  {
    const auto it = mvc::g_frames.find(fr.token);
    return it != mvc::g_frames.end() && it->second.fr.get() == &fr;
  }
}

extern "C" int mvcuda_token_ref(unsigned long long token)
{
  auto fr = mvc::frame_get(token);
  if (!fr)
    return MVCUDA_TOKEN_GONE;
  std::lock_guard<std::mutex> lk(mvc::g_mutex);
  mvc::Pin &p = mvc::g_pins[token];
  if (!p.fr)
    p.fr = fr;
  p.refs++;
  if (p.fr->refs++ == 0 && !registered(*p.fr))
    mvc::g_ref_bytes += p.fr->bytes;
  return 0;
}

extern "C" void mvcuda_token_unref(unsigned long long token)
{
  std::shared_ptr<mvc::DevFrame> last;
  std::lock_guard<std::mutex> lk(mvc::g_mutex);
  auto it = mvc::g_pins.find(token);
  if (it == mvc::g_pins.end() || it->second.refs <= 0)
    return;
  mvc::DevFrame &fr = *it->second.fr;
  if (--fr.refs == 0 && !registered(fr))
    mvc::g_ref_bytes -= fr.bytes;
  if (--it->second.refs == 0 && it->second.count == 0)
  {
    last = std::move(it->second.fr);
    mvc::g_pins.erase(it);
  }
}

extern "C" int mvcuda_token_hold(unsigned long long token)
{
  auto fr = mvc::frame_get(token);
  if (!fr)
    return MVCUDA_TOKEN_GONE;
  mvc::Held &h = mvc::t_held[mvc::t_held_pos++ % mvc::HOLDS];
  h.token = token;
  h.fr = fr;
  return 0;
}

extern "C" int mvcuda_memory_shortage(unsigned long long out[3])
{
  size_t free_b = 0, total_b = 0;
  if (!out || !mvc::g_short || !mvc::use_device() || cudaMemGetInfo(&free_b, &total_b) != cudaSuccess)
    return -4;
  out[0] = mvc::g_short;
  out[1] = free_b;
  out[2] = total_b;
  return 0;
}

extern "C" void mvcuda_frame_stats(MvCudaFrameStats *s)
{
  if (!s)
    return;
  std::lock_guard<std::mutex> lk(mvc::g_mutex);
  *s = mvc::g_stats;
  s->bytes = mvc::g_bytes + mvc::g_ref_bytes;
  s->budget = mvc::allowance();
  s->frames = mvc::g_frames.size();
}

extern "C" int mvcuda_frame_planes(const unsigned long long *in_tokens, int n_in, const int src_frame[3], const int src_plane[3],
  const MvCudaFrameFormat *out_fmt, unsigned long long producer, int frame, MvCudaTokenHeader *out)
{
  if (!in_tokens || n_in < 1 || n_in > 3 || !src_frame || !src_plane || !out_fmt || out_fmt->planes > 3 || !out)
    return -4;
  if (!mvc::use_device())
    return -1;
  std::shared_ptr<mvc::DevFrame> in[3];
  for (int i = 0; i < n_in; i++)
  {
    in[i] = mvc::frame_get(in_tokens[i]);
    if (!in[i])
      return MVCUDA_TOKEN_GONE;
    if (in[i]->f.bytes_per_sample != out_fmt->bytes_per_sample || in[i]->f.bits_per_sample != out_fmt->bits_per_sample)
      return -4;
  }
  auto dst = mvc::frame_alloc(*out_fmt);
  if (!dst)
    return -4;
  struct Copy
  {
    void *d;
    const void *s;
    size_t bytes;
  } cp[3] = {};
  const int np = out_fmt->planes;
  for (int p = 0; p < np; p++)
  {
    const int fi = src_frame[p], sp = src_plane[p];
    if (fi < 0 || fi >= n_in || sp < 0 || sp >= in[fi]->f.planes)
      return -4;
    const mvc::DevFrame &s = *in[fi];
    // planes are packed (pitch = width * bytes per sample): equal sizes give equal layouts, one linear copy per plane
    if (s.w[sp] != dst->w[p] || s.h[sp] != dst->h[p] || s.pitch[sp] != dst->pitch[p])
      return -4;
    cp[p] = Copy{ dst->plane[p], s.plane[sp], dst->pitch[p] * (size_t)dst->h[p] };
  }
  // the input buffers go back to their pools only once the pipeline stream has passed this op (stream-ordered reuse)
  mvc::pipe_submit([cp, np](cudaStream_t st) {
    for (int p = 0; p < np; p++)
      cudaMemcpyAsync(cp[p].d, cp[p].s, cp[p].bytes, cudaMemcpyDeviceToDevice, st);
  });
  mvc::frame_put(dst, producer, frame, *out);
  return 0;
}

extern "C" int mvcuda_frame_fields(const unsigned long long *in_tokens, int n_in, int first_row,
  const MvCudaFrameFormat *out_fmt, unsigned long long producer, int frame, MvCudaTokenHeader *out)
{
  if (!in_tokens || n_in < 1 || n_in > 2 || (first_row != 0 && first_row != 1) || !out_fmt || !out)
    return -4;
  if (!mvc::use_device())
    return -1;
  std::shared_ptr<mvc::DevFrame> in[2];
  for (int i = 0; i < n_in; i++)
  {
    in[i] = mvc::frame_get(in_tokens[i]);
    if (!in[i])
      return MVCUDA_TOKEN_GONE;
    if (in[i]->f.planes != out_fmt->planes || out_fmt->planes > 3 || in[i]->f.bytes_per_sample != out_fmt->bytes_per_sample
      || in[i]->f.bits_per_sample != out_fmt->bits_per_sample)
      return -4;
  }
  auto dst = mvc::frame_alloc(*out_fmt);
  if (!dst)
    return -2;
  mvc_slang_fd::FdCopy c[6] = {};
  int n = 0;
  unsigned char *const dbase = (unsigned char *)dst->plane[0]; // one buffer for all planes of a frame
  const unsigned char *const base[2] = { (const unsigned char *)in[0]->plane[0], (const unsigned char *)in[n_in - 1]->plane[0] };
  for (int p = 0; p < out_fmt->planes; p++)
  {
    const int pitch = (int)dst->pitch[p]; // planes are packed: a row is pitch bytes
    const int d = (int)((unsigned char *)dst->plane[p] - dbase);
    for (int i = 0; i < n_in; i++)
    {
      const mvc::DevFrame &s = *in[i];
      if (s.pitch[p] != dst->pitch[p] || (n_in == 1 ? s.h[p] != 2 * dst->h[p] : 2 * s.h[p] != dst->h[p]))
        return -4;
      const int src = (int)((const unsigned char *)s.plane[p] - base[i]);
      if (n_in == 1)
        c[n++] = { d, src + first_row * pitch, pitch, 2 * pitch, pitch, dst->h[p], i, 0 };
      else
        c[n++] = { d + (i ^ first_row) * pitch, src, 2 * pitch, pitch, pitch, s.h[p], i, 0 };
    }
  }
  mvc::pipe_submit([=](cudaStream_t st) {
    mvc_slang_fd::rows(dbase, base[0], base[1], c, n, st); // Sources/slang/fields.slang
  });
  mvc::frame_put(dst, producer, frame, *out);
  return 0;
}
