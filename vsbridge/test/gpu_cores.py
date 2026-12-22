"""GPU clips in several VapourSynth cores of one process, one after the other: python gpu_cores.py <plugin dir>

Every core has two GPU sources, and threads that make, read and drop filters on them at the same time (the filters share
the upload node of a source, so its last user often goes while another thread looks it up). The pictures must be right and
every source must be freed with its core: the Python function in front of it goes with it (a node reference left over in
the bridge would keep both).
"""
import gc
import os
import sys
import threading
import weakref

CORES = 4


def run(plugin_dir):
    import vapoursynth as vs

    class Policy(vs.EnvironmentPolicy):
        current = None

        def on_policy_registered(self, api):
            self.api = api

        def on_policy_cleared(self):
            pass

        def get_current_environment(self):
            return self.current

        def set_environment(self, env):
            old, self.current = self.current, env
            return old

        def is_alive(self, env):
            return env is self.current

    class Same:
        """The frame as it is; lives as long as the filter that calls it."""
        def __call__(self, n, f):
            return f

    policy = Policy()
    vs.register_policy(policy)
    bad, alive = [], []

    def work(core, srcs, seed):
        for k in range(40):
            i = (seed + k) % 2
            f = core.cuda.CudaDownload(core.cuda.CudaMerge(srcs[i], srcs[i], 0.5)).get_frame(k % 10)
            if f[0][5, 5] != 50 + 100 * i:
                bad.append((k, i, f[0][5, 5]))

    def use_core():
        core = vs.core.core
        core.std.LoadPlugin(os.path.join(plugin_dir, 'cudafilters.dll' if os.name == 'nt' else 'libcudafilters.so'))
        srcs = []
        for i in (0, 1):
            same = Same()
            alive.append(weakref.ref(same))
            c = core.std.BlankClip(format=vs.YUV420P8, width=640, height=360, length=10, color=[50 + 100 * i, 128, 128])
            srcs.append(core.std.GPUUpload(core.std.ModifyFrame(c, c, same)))
        threads = [threading.Thread(target=work, args=(core, srcs, t)) for t in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    for _ in range(CORES):
        policy.current = policy.api.create_environment()
        use_core()
        gc.collect()
        env, policy.current = policy.current, None
        policy.api.destroy_environment(env)
        del env
        gc.collect()
    freed = sum(r() is None for r in alive)
    ok = not bad and freed == len(alive)
    print('PASS' if ok else 'FAIL', '%d cores, %d of %d sources freed, %d wrong frames' % (CORES, freed, len(alive), len(bad)), bad[:3])
    return 0 if ok else 1


sys.exit(run(sys.argv[1]))
