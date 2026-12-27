"""Frames whose planes lie far apart in memory: AviSynth frames reach their planes by int offsets from one base address,
VapourSynth allocates every plane by itself. Where the memory lands is chance, so the bridge can be made to take each way:

  MVBRIDGE_FAR=1  the planes of every planar frame count as too far apart: of a token frame only the header's plane is
                  used, pictures are copied into one buffer, new frames are made in one
  MVBRIDGE_FAR=2  offsets up to the largest int

  python far_planes.py <plugin dir> [--threads=N]       (exit code 1 when a case fails)

Runs the cases in one process without the switch and one per value. The pictures have to be the same, and the bridge's
log (MVBRIDGE_DEBUG=1) must show that pictures were copied with MVBRIDGE_FAR=1 and token frames never.
"""
import hashlib
import os
import subprocess
import sys

COPIED = 'mvtools_vsbridge: VS planes too far apart'


def child():
    import numpy as np
    import vapoursynth as vs
    from vstest import core, load_cudafilters, load_mvtools
    load_cudafilters(sys.argv[1])
    load_mvtools(sys.argv[1])
    for a in sys.argv[2:]:
        if a.startswith('--threads='):
            core.num_threads = int(a[10:])
    C, M = core.cuda, core.mvpf

    def moving(fmt, w, h, n=10, seed=1):
        """A picture that moves by 2 samples per frame, with noise; every plane another one."""
        clip = core.std.BlankClip(format=fmt, width=w, height=h, length=n)
        big = np.random.default_rng(seed).integers(30, 220, (3, h // 4 + 2, w // 4 + 20))
        big = np.kron(big, np.ones((1, 4, 4), int))

        def fill(n, f):
            out = f.copy()
            rng = np.random.default_rng((seed, n))
            for p in range(out.format.num_planes):
                d = np.asarray(out[p])
                x = 2 * n // (d.shape[1] < w and 2 or 1)
                v = big[p, :d.shape[0], x:x + d.shape[1]] + rng.integers(0, 6, d.shape)
                d[:] = (v << (out.format.bits_per_sample - 8)).astype(d.dtype)
            return out
        c = core.std.ModifyFrame(clip, clip, fill)
        fr = list(c.frames())
        return core.std.ModifyFrame(clip, clip, lambda n, f: fr[n])

    def run(name, clip):
        """Prints the md5; the bridge's log lines of the case stand between the two marks."""
        print('CASE ' + name, file=sys.stderr, flush=True)
        try:
            m = hashlib.md5()
            for f in clip().frames(close=True):
                for p in range(f.format.num_planes):
                    m.update(np.asarray(f[p]).tobytes())
            r = m.hexdigest()
        except vs.Error as e:
            r = 'ERROR ' + str(e)
        print('CASE -', file=sys.stderr, flush=True)
        print('%s\t%s' % (name, r), flush=True)

    def vectors(sup, search, n=1):
        k = dict(blksize=8, overlap=4)
        return [search(sup, isb=isb, delta=d, **k) for d in range(1, n + 1) for isb in (1, 0)]

    def degrain(c, search=M.CudaMAnalyse, deg=M.CudaMDegrain2, n=2, **k):
        sup = M.CudaMSuper(c, pel=2, **k)
        return C.CudaDownload(deg(c, sup, *vectors(sup, search, n), thSAD=2000))

    def cpu_degrain(c):
        sup = M.MSuper(c, pel=2)
        return M.MDegrain1(c, sup, *vectors(sup, M.MAnalyse), thSAD=2000)

    def flow(c):
        sup = M.CudaMSuper(c, pel=2)
        return C.CudaDownload(M.CudaMFlowFps(c, sup, *vectors(sup, M.CudaMAnalyse), num=50, den=1))
    core.max_cache_size = 1000

    for name, w, h in (('GRAY8', 320, 176), ('GRAY16', 320, 176), ('YUV420P8', 320, 176), ('YUV420P16', 320, 176),
                       ('YUV444P8', 320, 176), ('YUV444P16', 320, 176), ('YUV420P8', 72, 64), ('YUV444P16', 72, 64),
                       ('YUV420P16', 40, 64), ('YUV420P8', 64, 64)):
        pic = core.std.AssumeFPS(moving(getattr(vs, name), w, h), fpsnum=25)
        other = moving(getattr(vs, name), w, h, seed=2)
        tag = '%s %dx%d, ' % (name, w, h)
        small = w * pic.format.bytes_per_sample < 72  # no room for the header: such clips have no token frames
        motion = w >= 72 and not name.startswith('GRAY')  # CudaMSuper takes YUV only
        if motion:
            run('picture ' + tag + 'CudaMSuper chain', lambda: degrain(pic))
        run('picture ' + tag + 'CPU chain', lambda: cpu_degrain(pic))
        if small:
            continue
        tok = C.CudaUpload(pic)
        tok_o = C.CudaUpload(other)
        run('token ' + tag + 'upload, download', lambda: C.CudaDownload(tok))
        run('token ' + tag + 'two filters', lambda: C.CudaDownload(C.CudaRemoveGrain(C.CudaTemporalSoften(tok, 2, 255, 255), 11)))
        if motion:
            run('token ' + tag + 'CudaMSuper chain', lambda: degrain(tok))
            run('token ' + tag + 'border 24x6', lambda: degrain(tok, hpad=24, vpad=6))
            # (72x64: the coarsest level of the search is one block in size)
            run('token ' + tag + 'no border', lambda: degrain(tok, hpad=0, vpad=0))
        run('mixed ' + tag + 'token + picture', lambda: C.CudaDownload(C.CudaMerge(tok, other, 0.3)))
        # every second frame of one clip a token frame
        mix = core.std.SelectEvery(core.std.Interleave([tok, pic]), 4, [0, 3])
        run('mixed ' + tag + 'frames of both kinds, merged', lambda: C.CudaDownload(C.CudaMerge(mix, tok_o, 0.3)))
        # CPU filters that take the picture out of the token frames
        run('cpu ' + tag + 'CPU search and super', lambda: cpu_degrain(tok))
        if motion:
            run('mixed ' + tag + 'CudaMSuper chain, frames of both kinds', lambda: degrain(mix))
            run('cpu ' + tag + 'CPU degrain behind CudaMSuper', lambda: degrain(tok, M.CudaMAnalyse, M.MDegrain2))
            run('mixed ' + tag + 'CudaMFlowFps', lambda: flow(tok))


def main():
    out = {}
    for far in ('', '1', '2'):
        env = dict(os.environ, MVBRIDGE_DEBUG='1', FAR_PLANES_CHILD='1', PYTHONIOENCODING='utf-8')
        env.pop('MVBRIDGE_FAR', None)
        if far:
            env['MVBRIDGE_FAR'] = far
        p = subprocess.run([sys.executable, '-W', 'ignore', os.path.abspath(__file__)] + sys.argv[1:], env=env,
                           capture_output=True, text=True, encoding='utf-8', errors='replace')
        if p.returncode:
            print(p.stdout[-2000:], p.stderr[-4000:])
            print('FAIL MVBRIDGE_FAR=%s: exit code %d' % (far, p.returncode))
            return 1
        copies, case = {}, '-'
        for line in p.stderr.splitlines():
            if line.startswith('CASE '):
                case = line[5:]
            elif COPIED in line:
                copies[case] = copies.get(case, 0) + 1
        out[far] = dict(line.split('\t') for line in p.stdout.splitlines() if '\t' in line), copies
    want = out[''][0]
    bad = 0 if want else 1
    for name, md5 in want.items():
        n = [out[far][1].get(name, 0) for far in out]
        why = []
        if md5.startswith('ERROR'):
            why.append(md5)
        for far in ('1', '2'):
            if out[far][0].get(name) != md5:
                why.append('MVBRIDGE_FAR=%s: %s' % (far, out[far][0].get(name)))
        if n[0] or n[2]:
            why.append('pictures copied without need')
        gray = 'GRAY' in name
        # only the pictures at the two ends may be copied: 10 into CudaUpload (the first case, then VapourSynth has the
        # token frames in its cache), 10 out of CudaDownload
        if name.startswith('token') and n[1] > (20 if 'upload' in name else 10):
            why.append('token frames copied')
        if name.startswith(('picture', 'mixed')) and not n[1] and not gray:
            why.append('the way for far planes did not run')
        bad += bool(why)
        print('%s %-62s copied %3d  %s' % ('FAIL' if why else 'PASS', name, n[1], '; '.join(why) or md5))
    print('%d cases, %d failed' % (len(want), bad))
    return 1 if bad else 0


if __name__ == '__main__':
    if os.environ.get('FAR_PLANES_CHILD'):
        child()
    else:
        sys.exit(main())
