"""vs_compare.py: CudaConvolution under VapourSynth (namespace cconv, through mvtools_vsbridge) must give the frames it
gives under AviSynth+. Both hosts build the same synthetic input: per plane, sample = (2x^2 + 3y^2 + xy + 13n(x + 1) +
7y) mod 2^bits (x, y plane coordinates, n frame number; exact in AviSynth+ Expr's float32).

usage: python vs_compare.py <plugin dir> [cpu|gpu|all] [case ...]
  plugin dir: CudaConvolution.dll with mvtools_vsbridge.dll (and mvtools_cuda / mvtools_gpu for the GPU cases)
  env FFMPEG: ffmpeg with AviSynth input (default ffmpeg); MVTOOLS_GPU_BACKEND as for the plugin
Needs AviSynth+ and a Python with vapoursynth and numpy. Exit code 1 on any difference.
"""
import hashlib
import os
import subprocess
import sys
import tempfile

FRAMES = 6
INPUTS = {  # name: width, height, layout, bits
    'hd422p10': (1920, 1080, '422', 10),
    'hd422p8': (1920, 1080, '422', 8),
    'hd444p16': (1920, 1080, '444', 16),
    'hd420p10': (1920, 1080, '420', 10),
    'sd422p10': (720, 576, '422', 10),
}
# name: input, arguments (AviSynth syntax; the VapourSynth call is derived from it)
CASES = {
    'table_540i': ('hd422p10', 'width=960, height=540'),
    'any_576i': ('hd422p10', 'width=720, height=576'),
    'any_576i_8': ('hd422p8', 'width=720, height=576'),
    'any_soft_576i': ('hd422p10', 'width=720, height=576, aperture="soft", h_alias=0.5'),
    'any_720p_444': ('hd444p16', 'width=1280, height=720, scan="progressive"'),
    'any_720p_420': ('hd420p10', 'width=1280, height=720, scan="progressive"'),
    'up_1080i': ('sd422p10', 'width=1920, height=1080'),
    'kernel_arrays': ('hd422p10', 'kernel_h=[0.25, 0.5, 0.25], kernel_v=[0.125, 0.75, 0.125], width=960, height=540'),
    'inline_json': ('sd422p10', 'preset="""{ "profiles": { "p": { "arith": "round_half_up", "offset_code": 512, '
                    '"intermediate_clip": null, "border": "replicate" } }, "h": { "1": { "profile": "p", '
                    '"luma": { "first": 0, "taps": [1] }, "chroma": { "first": 0, "taps": [1] } } }, '
                    '"v": { "1": { "profile": "p", "kernel": { "first": -1, "taps": [0.25, 0.5, 0.25] } } } '
                    '}"""'),
}


def pattern(bits):
    return 'sx sx * 2 * sy sy * 3 * + sx sy * + frameno 13 * sx 1 + * + sy 7 * + %d %%' % (1 << bits)


def avs_md5(plugin_dir, inp, args, cpu):
    w, h, layout, bits = INPUTS[inp]
    pt = {('420', 8): 'YV12', ('422', 8): 'YV16', ('444', 8): 'YV24'}.get((layout, bits), 'YUV%sP%d' % (layout, bits))
    e = pattern(bits)
    script = ('LoadPlugin("%s/CudaConvolution.dll")\n'
              'BlankClip(width=%d, height=%d, pixel_type="%s", length=%d, fps=50).KillAudio()'
              '.Expr("%s", "%s", "%s")\nCudaConvolution(%s, cpu=%s)\n'
              % (plugin_dir.replace('\\', '/'), w, h, pt, FRAMES, e, e, e, args, 'true' if cpu else 'false'))
    with tempfile.TemporaryDirectory() as tmp:
        avs = os.path.join(tmp, 'c.avs')
        with open(avs, 'w') as f:
            f.write(script)
        r = subprocess.run([os.environ.get('FFMPEG', 'ffmpeg'), '-hide_banner', '-nostdin', '-loglevel', 'error', '-i',
                            avs, '-c:v', 'rawvideo', '-f', 'framemd5', '-'], capture_output=True, text=True)
    md5s = [l.split(',')[-1].strip() for l in r.stdout.splitlines() if l and not l.startswith('#')]
    if r.returncode or not md5s:
        raise RuntimeError('AviSynth+: rc %d %s' % (r.returncode, r.stderr.strip()[-400:]))
    return md5s


def vs_args(args):
    """AviSynth named arguments -> Python keyword arguments (triple-quoted strings and arrays kept as they are)."""
    return args.replace('true', 'True').replace('false', 'False')


def vs_md5(core, vs, inp, args, cpu):
    import numpy as np
    w, h, layout, bits = INPUTS[inp]
    blank = core.std.BlankClip(width=w, height=h, format=getattr(vs, 'YUV%sP%d' % (layout, bits)), length=FRAMES,
                               fpsnum=50, fpsden=1)

    def fill(n, f):
        o = f.copy()
        for p in range(3):
            a = np.asarray(o[p])
            ph, pw = a.shape
            x = np.arange(pw, dtype=np.int64)[None, :]
            y = np.arange(ph, dtype=np.int64)[:, None]
            a[:, :] = ((2 * x * x + 3 * y * y + x * y + 13 * n * (x + 1) + 7 * y) % (1 << bits)).astype(a.dtype)
        return o
    src = core.std.ModifyFrame(blank, blank, fill)
    out = eval('core.cconv.CudaConvolution(src, %s, cpu=%s)' % (vs_args(args), cpu), {'core': core, 'src': src})
    md5s = []
    for n in range(out.num_frames):
        fr = out.get_frame(n)
        m = hashlib.md5()
        for p in range(fr.format.num_planes):
            m.update(np.ascontiguousarray(np.asarray(fr[p])).tobytes())
        md5s.append(m.hexdigest())
    return md5s


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    plugin_dir = os.path.abspath(sys.argv[1])
    mode = sys.argv[2] if len(sys.argv) > 2 else 'all'
    names = sys.argv[3:] or list(CASES)
    import vapoursynth as vs
    core = vs.core
    core.std.LoadPlugin(os.path.join(plugin_dir, 'CudaConvolution.dll'))
    if not hasattr(core, 'cconv'):
        sys.exit('namespace cconv missing (mvtools_vsbridge next to CudaConvolution.dll?)')
    bad = 0
    for cpu in {'cpu': [True], 'gpu': [False], 'all': [True, False]}[mode]:
        for case in names:
            inp, args = CASES[case]
            try:
                a = avs_md5(plugin_dir, inp, args, cpu)
                v = vs_md5(core, vs, inp, args, cpu)
                ok = a == v
                msg = 'same %d frames' % len(a) if ok else 'DIFFERENT (avs %d frames, vs %d)' % (len(a), len(v))
            except Exception as e:  # report and go on
                ok, msg = False, 'ERROR %s' % str(e).strip()[-300:]
            bad += not ok
            print('%-4s %-15s %s' % ('cpu' if cpu else 'gpu', case, msg), flush=True)
    print('FAILED %d' % bad if bad else 'all same')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
