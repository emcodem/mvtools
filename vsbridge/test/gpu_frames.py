"""VapourSynth GPU clips in the Cuda* filters and out of CudaDownload(vs_gpu=1) against the route through host memory.

  python gpu_frames.py <plugin dir> [case ...] [--cpu-route] [--threads=N]      (default: every case; exit code 1 when one fails)

On R82 or newer the GPU route has to run: the GPU library's own counters must show no copy from / to host memory. On an
older VapourSynth, or with --cpu-route (the two sides are on different GPUs), the same calls have to give the same
pictures as CPU clips. The evicted cases need MVCUDA_CACHE_MB=1: with it every part must have made frames again.
"""
import ctypes
import os
import sys
import time

import numpy as np
import vapoursynth as vs

from vstest import core, lib_name, load_cudafilters, load_mvtools

R = core.core_version.release_major if hasattr(core, 'core_version') else 0
GPU_API = hasattr(core.std, 'GPUUpload')
NEW = R >= 82
FORMATS = {'gray8': vs.GRAY8, 'gray16': vs.GRAY16, '420p8': vs.YUV420P8, '422p10': vs.YUV422P10, '444p12': vs.YUV444P12,
           '420p16': vs.YUV420P16, '422p8': vs.YUV422P8, '444p16': vs.YUV444P16}
GPU_ROUTE = NEW and '--cpu-route' not in sys.argv
TINY_CACHE = os.environ.get('MVCUDA_CACHE_MB') == '1'


class Stats(ctypes.Structure):
    """MvCudaFrameStats of mvcuda.h."""
    _fields_ = [(n, ctypes.c_ulonglong) for n in ('bytes', 'budget', 'frames', 'uploads', 'downloads', 'evictions',
                                                  'regenerations', 'lookups_gone', 'redirects', 'upload_hits')]


def stats():
    s = Stats()
    # the library the plugins loaded (one per process and path)
    ctypes.CDLL(os.path.join(os.path.abspath(sys.argv[1]), lib_name('mvtools_gpu'))).mvcuda_frame_stats(ctypes.byref(s))
    return s


class Route:
    """Around a comparison: on the GPU route no frame may have come from (up) / gone to (down) host memory."""
    def __init__(self, what, up=False, down=False, again=0):
        self.what, self.up, self.down, self.again = what, up, down, again

    def __enter__(self):
        self.s = stats()

    def __exit__(self, et, *_):
        if et:
            return
        a, b = self.s, stats()
        if GPU_ROUTE and self.up:
            assert b.uploads == a.uploads, '%s: %d frames uploaded from host memory' % (self.what, b.uploads - a.uploads)
        if GPU_ROUTE and self.down:
            assert b.downloads == a.downloads, '%s: %d frames went to host memory' % (self.what, b.downloads - a.downloads)
        if self.again:
            print('  %s: %d frames made again, %d evictions, %d uploads, %d downloads' % (
                self.what, b.regenerations - a.regenerations, b.evictions - a.evictions, b.uploads - a.uploads,
                b.downloads - a.downloads))
            assert not TINY_CACHE or b.regenerations - a.regenerations >= self.again, self.what + ': too few made again'


def noise(fmt, w, h, n, seed=1):
    """Different random samples in every frame and plane (an exchanged frame, plane or row cannot pass)."""
    clip = core.std.BlankClip(format=fmt, width=w, height=h, length=n, keep=False)

    def fill(n, f):
        out = f.copy()
        rng = np.random.default_rng((seed, n))
        for p in range(out.format.num_planes):
            a = np.asarray(out[p])
            a[:] = rng.integers(0, 1 << out.format.bits_per_sample, a.shape, dtype=a.dtype)
        out.props['TestFrame'] = n
        return out
    return core.std.ModifyFrame(clip, clip, fill)


def is_gpu(clip):
    return bool(getattr(clip, 'gpu_resident', False))


def cpu(clip):
    return core.std.GPUDownload(clip) if is_gpu(clip) else clip


def same(a, b, what, label=True):
    assert len(a) == len(b), what
    for n, (x, y) in enumerate(zip(a.frames(close=True), b.frames(close=True))):
        for p in range(x.format.num_planes):
            d = np.asarray(x[p]) != np.asarray(y[p])
            assert not d.any(), '%s: frame %d plane %d: %d samples differ' % (what, n, p, d.sum())
        assert not label or y.props.get('TestFrame') == n, '%s: frame %d: properties lost' % (what, n)


def info(clip):
    """What has to be the same on every route: format, size, rate and the properties of the frames."""
    return ((clip.format.id, clip.width, clip.height, clip.fps, len(clip)),
            [sorted((k, v) for k, v in f.props.items()) for f in clip.frames(close=True)])


def gpu(clip):
    return core.std.GPUUpload(clip) if GPU_API else clip


def up(clip):
    return core.cuda.CudaUpload(gpu(clip))


def case_roundtrip():
    for name, fmt in FORMATS.items():
        for w, h in ((1920, 1080), (720, 576), (128, 34)):
            src = noise(fmt, w, h, 12)
            tag = '%s %dx%d' % (name, w, h)
            with Route(tag + ' in', up=True):
                same(src, core.cuda.CudaDownload(up(src)), tag + ' in')
            with Route(tag + ' out', down=True):
                same(src, cpu(core.cuda.CudaDownload(core.cuda.CudaUpload(src), vs_gpu=1)), tag + ' out')
            with Route(tag + ' in + out', up=True, down=True):
                same(src, cpu(core.cuda.CudaDownload(up(src), vs_gpu=1)), tag + ' in + out')


def case_other_formats():
    """Formats the device frames do not have: the same pictures or the same error as without GPU clips."""
    def run(make):
        try:
            return [[np.asarray(f[p]).copy() for p in range(f.format.num_planes)] for f in make().frames(close=True)]
        except vs.Error as e:
            return str(e)
    for fmt in (vs.YUV440P8, vs.YUV411P8, vs.RGB24, vs.RGB48, vs.GRAYS, vs.YUV444PS):
        src = core.std.BlankClip(format=fmt, width=640, height=360, length=3)
        name = src.format.name
        want = run(lambda: core.cuda.CudaDownload(core.cuda.CudaUpload(src)))
        for what, make in (('in', lambda: core.cuda.CudaDownload(up(src))),
                           ('out', lambda: cpu(core.cuda.CudaDownload(core.cuda.CudaUpload(src), vs_gpu=1)))):
            got = run(make)
            tag = '%s %s' % (name, what)
            assert isinstance(got, str) == isinstance(want, str), '%s: %s / %s' % (tag, got if isinstance(got, str) else 'pictures', want if isinstance(want, str) else 'pictures')
            if isinstance(want, str):
                assert got == want, '%s: %s / %s' % (tag, got, want)
            else:
                assert all((x == y).all() for a, b in zip(got, want) for x, y in zip(a, b)), tag
        print('  %s: %s' % (name, want if isinstance(want, str) else 'same pictures'))


def chains():
    """name -> (filter chain of two clips, whether every frame stays on the GPU). False: CudaMFlowFps makes the last ones
    on the CPU. None: pelclip is read as pixels, so no token clip can be given to it."""
    c = core.cuda
    out = {
        'one clip': (lambda a, b: c.CudaRemoveGrain(c.CudaTemporalSoften(a, 2, 255, 255), 11), True),
        'field order': (lambda a, b: c.CudaBob(core.std.SetFieldBased(a, 1)), True),
        'two clips': (lambda a, b: c.CudaMerge(a, b, 0.3), True),
        'three clips': (lambda a, b: c.CudaClamp(a, b, a, 3, 5, Y=3, U=3, V=3), True)}
    m = core.mvpf

    def vectors(a, **k):
        sup = m.CudaMSuper(a, pel=2)
        return sup, [m.CudaMAnalyse(sup, isb=isb, delta=d, blksize=16, overlap=8, **k) for d in (1, 2) for isb in (1, 0)]

    def degrain(a, b):
        sup, v = vectors(a)
        return m.CudaMDegrain2(a, sup, *v, thSAD=10000, thSCD1=10000)

    def flowfps(a, b):
        sup, v = vectors(a)
        return m.CudaMFlowFps(a, sup, v[0], v[1], num=50, den=1, thSCD1=10000)

    def compensate(a, b):
        sup, v = vectors(a)
        return m.CudaMCompensate(b, sup, m.CudaMRecalculate(sup, v[0], blksize=8, overlap=4), thSCD1=10000)
    out.update({'CudaMDegrain2': (degrain, True), 'CudaMFlowFps': (flowfps, False), 'CudaMCompensate': (compensate, True),
                'CudaBM3D (optional clip)': (lambda a, b: m.CudaBM3D(a, ref=b, sigma=[3.0], radius=1), True)})
    if os.environ.get('CUDA_CPU_FALLBACK') == '1':
        out['pelclip'] = (lambda a, b: m.CudaMDegrain1(
            a, m.CudaMSuper(a, pel=2, pelclip=gpu(core.resize.Point(cpu(b), b.width * 2, b.height * 2))),
            *vectors(a)[1][:2], thSAD=10000, thSCD1=10000), None)
    for p in core.plugins():
        for f in p.functions():
            if f.name == 'CudaConvolution':
                out[f.name] = (lambda a, b, f=f: f(a, scan='progressive', width=a.width // 2, height=a.height // 2,
                                                   token_out=1), True)
            elif f.name == 'CudaSplatFps':
                # exact: the fast path is not the same from run to run
                out[f.name] = (lambda a, b, f=f: f(a, 50, 1, exact=1), True)
    return out


def case_chain():
    """Every kind of filter with GPU clips as they are, with an explicit CudaUpload, and with one GPU and one CPU clip,
    against CPU clips; the GPU clip also goes on into a filter of VapourSynth."""
    a, b = (core.std.AssumeFPS(noise(vs.YUV420P8, 640, 360, 12, seed), fpsnum=25) for seed in (1, 2))
    for name, (f, on_gpu) in chains().items():
        ref = frozen(core.cuda.CudaDownload(f(a, b)))
        want = info(ref)
        for how, x, y in (('GPU clips', gpu(a), gpu(b)), ('CudaUpload', up(a), up(b)), ('GPU + CPU clip', gpu(a), b),
                          ('CPU + GPU clip', a, gpu(b))):
            if on_gpu is None and how == 'CudaUpload':
                continue
            tag = '%s, %s' % (name, how)
            got = core.cuda.CudaDownload(f(x, y), vs_gpu=1)
            pure = on_gpu and '+' not in how
            with Route(tag, up=pure, down=pure):
                for _ in got.frames(close=True):
                    pass
            same(ref, cpu(got), tag, label=False)
            assert info(cpu(got)) == want, tag + ': other clip info or frame properties'
        if GPU_API and NEW:
            same(core.std.Expr(ref, 'x 3 +'), cpu(core.std.Expr(got, 'x 3 +')), name + ' + std.Expr on the GPU', label=False)
        print('  ' + name)


def frozen(c):
    """The frames of c, computed now (so that a later comparison does not run c's filters)."""
    fr = [f for f in c.frames()]
    return core.std.ModifyFrame(core.std.BlankClip(c, keep=True), core.std.BlankClip(c, keep=True), lambda n, f: fr[n])


def case_plain_input():
    """vs_gpu with an input that is no token clip."""
    src = noise(vs.YUV422P10, 640, 360, 10)
    same(src, cpu(core.cuda.CudaDownload(src, vs_gpu=1)), 'plain input')


def case_shared_input():
    """The GPU source has two consumers (VapourSynth copies the frames then)."""
    src = gpu(noise(vs.YUV420P8, 640, 360, 20))
    a = core.cuda.CudaDownload(core.cuda.CudaUpload(src))
    same(cpu(src), a, 'shared input')
    same(a, core.cuda.CudaDownload(core.cuda.CudaUpload(src)), 'shared input, second filter')
    # every filter on one GPU clip reads the same copies, another GPU clip has its own (made: the copies + the result)
    a, b = (noise(vs.YUV420P8, 640, 360, 20, seed) for seed in (1, 2))
    ga, gb = gpu(a), gpu(b)
    for x, gx, copies in ((a, ga, 1), (b, gb, 2)):
        ref = frozen(core.cuda.CudaDownload(core.cuda.CudaClamp(a, x, a, 3, 5, Y=3, U=3, V=3)))
        s = stats()
        same(ref, core.cuda.CudaDownload(core.cuda.CudaClamp(ga, gx, ga, 3, 5, Y=3, U=3, V=3)), 'shared copies', label=False)
        e = stats()
        made = e.frames + e.evictions - s.frames - s.evictions
        assert not GPU_ROUTE or TINY_CACHE or made == 20 * (copies + 1), '%d device frames made from %d GPU clips' % (made, copies)


def case_evicted():
    """With MVCUDA_CACHE_MB=1: all token frames are made first and stay in VapourSynth's cache, so their device frames
    are gone when the consumer asks for them. The only producer here is CudaUpload, so every frame made again went
    through it, and without a host upload it was copied from the GPU clip."""
    src = noise(vs.YUV420P8, 1920, 1080, 48)
    for down in (False, True):
        u = up(src)
        core.std.SetVideoCache(u, mode=1, fixedsize=1, maxsize=48)
        with Route('evicted ' + ('out' if down else 'in'), up=True, down=down, again=24):
            for f in u.frames(close=True):
                pass
            d = cpu(core.cuda.CudaDownload(u, vs_gpu=1)) if down else core.cuda.CudaDownload(u)
            same(src, d, 'evicted')

def case_evicted_chain():
    """The same with GPU filters behind it: several frames per call, made again inside the filters' own calls."""
    src = noise(vs.YUV420P8, 1280, 720, 60)

    def f(c):
        return core.cuda.CudaRemoveGrain(core.cuda.CudaTemporalSoften(c, 3, 255, 255), 11)
    ref = frozen(core.cuda.CudaDownload(f(core.cuda.CudaUpload(src))))
    with Route('evicted chain', up=True, down=True, again=24):
        same(ref, cpu(core.cuda.CudaDownload(f(up(src)), vs_gpu=1)), 'evicted chain')

def case_residency():
    c = core.cuda.CudaDownload(core.cuda.CudaUpload(noise(vs.YUV420P8, 320, 240, 2)), vs_gpu=1)
    print('  output is a %s clip' % ('GPU' if is_gpu(c) else 'CPU'))
    assert is_gpu(c) == GPU_ROUTE, 'wrong residency'
    assert is_gpu(core.cuda.CudaDownload(c, vs_gpu=1)) == GPU_ROUTE, 'a GPU clip did not pass through'
    host = core.cuda.CudaDownload(c)
    assert not is_gpu(host), 'a GPU clip without vs_gpu'
    same(cpu(c), host, 'GPU clip into CudaDownload')


def bench_uploads():
    """Not a default case: a light and a degrain chain from a GPU source, given to the filters as it is and through a
    std.GPUDownload per argument, alternating. BENCH_KEEP=1: a filter kept over all passes, so every pass reads the same
    upload node; the library's counters per pass show what that costs."""
    w, h, n = (int(v) for v in os.environ.get('BENCH_SIZE', '1920x1080x600').split('x'))
    src = gpu(noise(vs.YUV420P8, w, h, 20))
    core.std.SetVideoCache(src, mode=1, fixedsize=1, maxsize=20)
    src = core.std.Loop(src, n // 20)
    keep = core.cuda.CudaUpload(src) if os.environ.get('BENCH_KEEP') else None

    def merge(arg):
        return core.cuda.CudaMerge(arg(), arg())

    def degrain(arg):
        sup = core.mvpf.CudaMSuper(arg(), pel=2)
        v = [core.mvpf.CudaMAnalyse(sup, isb=isb, delta=d, blksize=16, overlap=8) for d in (1, 2) for isb in (1, 0)]
        return core.mvpf.CudaMDegrain2(arg(), sup, *v)
    for chain in (merge, degrain):
        fps = {'GPU clip': [], 'host': []}
        for k in range(int(os.environ.get('BENCH_PASSES', '7'))):
            for name, arg in (('GPU clip', lambda: src), ('host', lambda: cpu(src)))[::1 if k % 2 else -1]:
                c = core.cuda.CudaDownload(chain(arg), vs_gpu=1)
                s, t = stats(), time.perf_counter()
                for _ in c.frames(close=True):
                    pass
                fps[name].append(n / (time.perf_counter() - t))
                e = stats()
                if keep:
                    print('  %s %-8s %7.1f fps' % (chain.__name__, name, fps[name][-1]), *(
                        '%s %d' % (f, getattr(e, f) - getattr(s, f)) for f in ('uploads', 'evictions', 'regenerations')),
                        'held %d of %d MB' % (e.bytes >> 20, e.budget >> 20))
                del c
        for name, v in fps.items():
            print('  %-7s %-8s median %7.1f fps, %.1f .. %.1f' % (chain.__name__, name, np.median(v), min(v), max(v)), flush=True)


def bench_blocks():
    """Not a default case: a UHD 16 bit 4:4:4 GPU source held in VapourSynth's cache (3 GB, many of its memory blocks),
    read three times. MVG_VK_LOG=1 prints the imports of those blocks at the end."""
    n = int(os.environ.get('BENCH_FRAMES', '60'))
    c = core.std.BlankClip(format=vs.YUV444P16, width=3840, height=2160, length=1, keep=True)
    src = core.std.Splice([core.std.BlankClip(c, color=[i * 900, 65535 - i * 800, i * 700]) for i in range(n)])
    g = core.std.GPUUpload(src)
    core.std.SetVideoCache(g, mode=1, fixedsize=1, maxsize=n)
    u = core.cuda.CudaUpload(g)
    core.std.SetVideoCache(u, mode=0)
    for k in range(4):
        t = time.perf_counter()
        for _ in u.frames(close=True):
            pass
        print('  pass %d: %.0f fps' % (k + 1, n / (time.perf_counter() - t)))
    same(src, core.cuda.CudaDownload(u), 'blocks', label=False)


def main():
    load_cudafilters(sys.argv[1])
    load_mvtools(sys.argv[1])
    for name in ('CudaConvolution', 'splatfps'):
        core.std.LoadPlugin(os.path.join(os.path.abspath(sys.argv[1]), lib_name(name)))
    for a in sys.argv[2:]:
        if a.startswith('--threads='):
            core.num_threads = int(a[10:])
    names = [a for a in sys.argv[2:] if not a.startswith('--')] or [k[5:] for k in globals() if k.startswith('case_')]
    print('VapourSynth R%d, GPU API %s' % (R, GPU_API))
    bad = 0
    for n in names:
        try:
            globals()[n if n.startswith('bench_') else 'case_' + n]()
            print('PASS', n, flush=True)
        except Exception as e:
            bad += 1
            print('FAIL', n, '-', type(e).__name__, e, flush=True)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
