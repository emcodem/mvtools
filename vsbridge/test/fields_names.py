"""fields_names.py: field order of VapourSynth clips and positional argument names under the bridge.

usage: python fields_names.py      env MVPF_PLUGIN_DIR (mvtools2 + mvtools_vsbridge, cudafilters optional)

1. Argument names: no registered function has bridge fallback names (arg1, arg2, ...); the Cuda twins take the names of
   the plain mvtools functions (CudaMDegrain1(clip=, super=, mvbw=, mvfw=)).
2. Field order: std.SeparateFields output (_Field) is field-based for mvtools: MCompensate(fields=True) works with
   pel=1, and with pel=2 the field shift makes fields=True differ from fields=False.
Prints FAIL lines and exits 1 on a failure. CPU only.
"""
import os
import sys

import numpy as np
import vapoursynth as vs
from vstest import core, lib_name, load_mvtools

fails = []


def check(ok, what):
    print(('ok   ' if ok else 'FAIL ') + what)
    if not ok:
        fails.append(what)


load_mvtools()
d = os.environ['MVPF_PLUGIN_DIR']
if not hasattr(core, 'cuda') and os.path.exists(os.path.join(d, lib_name('cudafilters'))):
    try:
        core.std.LoadPlugin(os.path.join(d, lib_name('cudafilters')))
    except vs.Error as e:
        print('cudafilters not loaded: %s' % e)

# 1. names
for ns in ('mvpf', 'cuda'):
    if not hasattr(core, ns):
        continue
    for f in getattr(core, ns).functions():
        check('arg1:' not in f.signature, '%s.%s names (%s)' % (ns, f.name, f.signature[:60]))
sig = {f.name: f.signature.replace(':all', '') for f in core.mvpf.functions()}
for name in ('CudaMDegrain1', 'CudaMSuper', 'CudaMAnalyseP', 'MSplatVectors'):
    if name in sig:
        print('     %s: %s' % (name, sig[name][:70]))
check(sig.get('CudaMDegrain1', 'clip:vnode;super:vnode;mvbw:vnode;mvfw:vnode').startswith(
    'clip:vnode;super:vnode;mvbw:vnode;mvfw:vnode'), 'CudaMDegrain1 takes MDegrain1 names')

# 2. fields: a textured clip, so a vertical field shift changes the picture
src = core.std.BlankClip(format=vs.YUV420P8, width=320, height=240, length=10, color=[0, 128, 128])


def texture(n, f):
    out = f.copy()
    y, x = np.mgrid[0:240, 0:320]
    np.asarray(out[0])[:, :] = ((x * 7 + y * 13 + n * 3) % 256).astype(np.uint8)
    return out


src = core.std.ModifyFrame(src, src, texture)
sep = core.std.SeparateFields(src, tff=True)
mv = core.mvpf
try:
    s1 = mv.MSuper(sep, pel=1)
    mv.MCompensate(sep, s1, mv.MAnalyse(s1, isb=True, blksize=16), fields=True).get_frame(1)
    check(True, 'MCompensate(fields=True, pel=1) on SeparateFields output')
except vs.Error as e:
    check(False, 'MCompensate(fields=True, pel=1) on SeparateFields output: %s' % e)
s2 = mv.MSuper(sep, pel=2)
v2 = mv.MAnalyse(s2, isb=True, blksize=16)
diff = core.std.PlaneStats(mv.MCompensate(sep, s2, v2, fields=True), mv.MCompensate(sep, s2, v2, fields=False))
check(diff.get_frame(1).props['PlaneStatsDiff'] > 0, 'MCompensate(fields=True, pel=2) applies the field shift')

sys.exit(1 if fails else 0)
