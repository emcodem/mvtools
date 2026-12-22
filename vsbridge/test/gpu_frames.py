"""VapourSynth GPU frames through CudaUpload / CudaDownload(vs_gpu=1) against the route through host memory.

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

from vstest import core, lib_name, load_cudafilters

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


def up(clip):
    return core.cuda.CudaUpload(core.std.GPUUpload(clip) if GPU_API else clip)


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


def case_chain():
    """GPU filters between, both routes; the GPU clip also goes on into a filter of VapourSynth."""
    src = noise(vs.YUV420P8, 1280, 720, 40)

    def f(c):
        return core.cuda.CudaRemoveGrain(core.cuda.CudaTemporalSoften(c, 2, 255, 255), 11)
    ref = core.cuda.CudaDownload(f(core.cuda.CudaUpload(src)))
    ref = frozen(ref)
    got = core.cuda.CudaDownload(f(up(src)), vs_gpu=1)
    with Route('chain', up=True, down=True):
        same(ref, cpu(got), 'chain')
    if GPU_API and NEW:
        same(core.std.Expr(ref, 'x 3 +'), cpu(core.std.Expr(got, 'x 3 +')), 'chain + std.Expr on the GPU')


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
    src = core.std.GPUUpload(noise(vs.YUV420P8, 640, 360, 20)) if GPU_API else noise(vs.YUV420P8, 640, 360, 20)
    a = core.cuda.CudaDownload(core.cuda.CudaUpload(src))
    same(cpu(src), a, 'shared input')
    same(a, core.cuda.CudaDownload(core.cuda.CudaUpload(src)), 'shared input, second filter')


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
    assert not is_gpu(core.cuda.CudaDownload(core.cuda.CudaUpload(cpu(c)))), 'a GPU clip without vs_gpu'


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
