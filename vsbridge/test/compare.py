"""compare.py: the same mvtools2 chains in AviSynth+ (avsmd5) and VapourSynth (vsmd5.py, mvtools_vsbridge) on the same
raw input with the same libmvtools2.so; the framemd5 of both must be identical.

usage: python compare.py [chain ...]      (inputs from gen_inputs.py; Windows: <chain>:direct reads the AviSynth side
                                           without SrcBuffer)
       python compare.py cpu | gpu | cf   (the CPU chains / the gpu_* chains / the cudafilters chains; default: cpu gpu)
env:   MVPF_PLUGIN_DIR  folder with libmvtools2.so and libmvtools_vsbridge.so (+ libmvtools_gpu.so or libmvtools_cuda.so for the GPU chains;
                        without it the gpu_* chains run the CPU fallback in both hosts and must still match); Windows:
                        mvtools2.dll, mvtools_vsbridge.dll, mvtools_gpu.dll / mvtools_cuda.dll, cudafilters.dll
       MVPF_CLIPS       folder with seg1_40.yuv, seg1_40_hd420p8.yuv, seg1_40_hd444p10.yuv (default ~/clips)
       AVSMD5           avsmd5 binary (default ~/opt/bin/avsmd5; Windows: avsmd5.py next to this file, AviSynth+'s C API)
       MVPF_THREADS     VapourSynth threads (default: VS's own)
Windows: AviSynth+ has no RawSource, so the AviSynth side reads lossless FFV1 copies of the raw files (<name>.mkv next to
the .yuv, made by `python compare.py mkv` with ffmpeg) through LSMASHSource ($MVPF_LSMASH = LSMASHSource.dll); the chains
`source*` check that both hosts see the same input. The AviSynth side reads through the frame buffer SrcBuffer:
$SRCBUFFER_DLL = srcbuffer.dll (default: next to LSMASHSource.dll; none: without it). `cpu` and `gpu` also run the chains in
DIRECT without it. lin_cpu / lin_gpu use the AviSynth script built in here (Linux:
~/build/test/lin_*.avs when present).
"""
import os
import re
import subprocess
import sys
import time

WIN = sys.platform == 'win32'
HERE = os.path.dirname(os.path.abspath(__file__))
CLIPS = os.environ.get('MVPF_CLIPS', os.path.expanduser('~/clips')).replace('\\', '/')
PLUGINS = os.environ.get('MVPF_PLUGIN_DIR', os.path.expanduser('~/build/test/vsplugins')).replace('\\', '/')
AVSMD5 = os.environ.get('AVSMD5', os.path.join(HERE, 'avsmd5.py') if WIN else os.path.expanduser('~/opt/bin/avsmd5'))
TMP = os.environ.get('TMPDIR', os.environ.get('TEMP', '/tmp')).replace('\\', '/')
LSMASH = os.environ.get('MVPF_LSMASH', '').replace('\\', '/')  # Windows: LSMASHSource.dll, required there


def lib_name(name):
    return name + '.dll' if WIN else 'lib%s.so' % name


# raw inputs: name -> (file, width, height, AviSynth pixel type, VS format, ffmpeg pix_fmt)
RAW = {
    'uhd422p10': ('seg1_40.yuv', 3840, 2160, 'YUV422P10', 'vs.YUV422P10', 'yuv422p10le'),
    'hd420p8': ('seg1_40_hd420p8.yuv', 1920, 1080, 'YV12', 'vs.YUV420P8', 'yuv420p'),
    'hd444p10': ('seg1_40_hd444p10.yuv', 1920, 1080, 'YUV444P10', 'vs.YUV444P10', 'yuv444p10le'),
}


def srcbuffer():
    """path of srcbuffer.dll (github.com/emcodem/avisynth_srcbuffer), '' with SRCBUFFER_DLL=none"""
    p = os.environ.get('SRCBUFFER_DLL') or os.path.join(os.path.dirname(LSMASH), 'srcbuffer.dll')
    if p.lower() == 'none':
        return ''
    if not os.path.isfile(p):
        sys.exit(f'{p} not found: set SRCBUFFER_DLL to srcbuffer.dll (github.com/emcodem/avisynth_srcbuffer), or to '
                 'none to read the source without a frame buffer')
    return os.path.abspath(p).replace('\\', '/')

BUFFER = '.SrcBuffer().Prefetch(1)' if WIN and os.environ.get('SRCBUFFER_DLL', '').lower() != 'none' else ''


def avs_plugins():
    """AviSynth lines loading the source plugins (Windows)"""
    if not WIN:
        return ''
    if not LSMASH:
        sys.exit('set MVPF_LSMASH (LSMASHSource.dll)')
    return ''.join('LoadPlugin("%s")\n' % p for p in (LSMASH, srcbuffer()) if p)


def avs_raw(name):
    f, w, h, pt, _, _ = RAW[name]
    if WIN:  # the lossless FFV1 copy (docstring); cache=false: no .lwi file next to the clip. CombinePlanes sets the
        # pixel type RawSource reports (LSMASH gives I420 for 4:2:0 8 bit; MAnalyse stores the type in the vector header)
        return ('CombinePlanes(LWLibavVideoSource("%s/%s", cache=false)%s, planes="YUV", source_planes="YUV", '
                'pixel_type="%s").AssumeFPS(30000, 1001)' % (CLIPS, f.replace('.yuv', '.mkv'), BUFFER, pt))
    return 'RawSource("%s/%s", %d, %d, "%s", 30000, 1001)' % (CLIPS, f, w, h, pt)


def vs_raw(name):
    f, w, h, _, fmt, _ = RAW[name]
    return "raw_source('%s/%s', %d, %d, %s, 30000, 1001)" % (CLIPS, f, w, h, fmt)


# the stored test chains of the Linux setup (~/build/test/lin_cpu.avs, lin_gpu.avs) where that file is missing
LIN_AVS = ('LoadPlugin("{plugins}/{mvtools2}")\n'
           'm = {src}\n'
           'pre = m\n'
           'supf = MSuper(pre, pel=2, hpad=16, vpad=16, rfilter=4)\n'
           'sup = MSuper(m, pel=2, hpad=16, vpad=16, rfilter=4, levels=1)\n'
           'bv = MAnalyse(supf, isb=true, blksize=32, overlap=16, search=3, searchparam=2, truemotion=true, chroma=true, '
           'gpu={gpu})\n'
           'fv = MAnalyse(supf, isb=false, blksize=32, overlap=16, search=3, searchparam=2, truemotion=true, chroma=true, '
           'gpu={gpu})\n'
           'bv = MRecalculate(sup, bv, blksize=16, overlap=8, thSAD=100, search=3, searchparam=2, truemotion=true, '
           'chroma=true, gpu={gpu})\n'
           'fv = MRecalculate(sup, fv, blksize=16, overlap=8, thSAD=100, search=3, searchparam=2, truemotion=true, '
           'chroma=true, gpu={gpu})\n'
           'out = MFlowFps(m, sup, bv, fv, num=24000, den=1001, mask=2, ml=200, blend=false, mt=true)\n'
           'return out.Prefetch(6)\n')

# source name -> (AviSynth source, VapourSynth source)
SOURCES = {n: (avs_raw(n), vs_raw(n)) for n in RAW}
# planar RGB: the 4:4:4 planes relabelled (no chain uses it yet: mvtools2's MAnalyse accepts YUV only) without arithmetic
# (G=Y, B=U, R=V) on both sides
SOURCES['hdrgbp10'] = ('CombinePlanes(%s, planes="GBR", source_planes="YUV", pixel_type="RGBP10")' % avs_raw('hd444p10'),
                       'core.std.ShufflePlanes(%s, planes=[2, 0, 1], colorfamily=vs.RGB)' % vs_raw('hd444p10'))

# odd plane sizes: hd420p8 cropped by 2 right / 2 bottom = 1918x1078, chroma planes 959x539 (the GPU super build accepts odd
# plane sizes; used by the gpu_odd_* chains)
SOURCES['odd420p8'] = ('Crop(%s, 0, 0, -2, -2)' % avs_raw('hd420p8'),
                       'core.std.CropRel(%s, right=2, bottom=2)' % vs_raw('hd420p8'))

# common analysis prefixes (AviSynth, VapourSynth)
ANA = ('sup = MSuper(c, pel=2)\n'
       'bv = MAnalyse(sup, isb=true, blksize=16, overlap=8)\n'
       'fv = MAnalyse(sup, isb=false, blksize=16, overlap=8)\n',
       'sup = mv.MSuper(c, pel=2)\n'
       'bv = mv.MAnalyse(sup, isb=True, blksize=16, overlap=8)\n'
       'fv = mv.MAnalyse(sup, isb=False, blksize=16, overlap=8)\n')

# name -> (source, AviSynth body, VapourSynth body); the body leaves the result in `out`
CHAINS = {
    'source': ('hd444p10', 'out = c\n', 'out = c\n'),  # both hosts read the same input (Windows: FFV1 vs raw)
    'source_420': ('hd420p8', 'out = c\n', 'out = c\n'),
    'source_uhd': ('uhd422p10', 'out = c\n', 'out = c\n'),
    'vectors': ('hd420p8', ANA[0] + 'out = bv\n', ANA[1] + 'out = bv\n'),
    'storevect': ('hd420p8', ANA[0] + 'out = MStoreVect(bv, fv)\n', ANA[1] + 'out = mv.MStoreVect([bv, fv])\n'),
    'restorevect': ('hd420p8',
                    ANA[0] + 'st = MStoreVect(bv, fv)\nout = MCompensate(c, sup, MRestoreVect(st, index=1))\n',
                    ANA[1] + 'st = mv.MStoreVect([bv, fv])\nout = mv.MCompensate(c, sup, mv.MRestoreVect(st, index=1))\n'),
    'compensate': ('hd444p10', ANA[0] + 'out = MCompensate(c, sup, fv)\n', ANA[1] + 'out = mv.MCompensate(c, sup, fv)\n'),
    'degrain2': ('hd420p8',
                 'sup = MSuper(c, pel=2)\n'
                 'bv1 = MAnalyse(sup, isb=true, delta=1, blksize=16, overlap=8)\n'
                 'fv1 = MAnalyse(sup, isb=false, delta=1, blksize=16, overlap=8)\n'
                 'bv2 = MAnalyse(sup, isb=true, delta=2, blksize=16, overlap=8)\n'
                 'fv2 = MAnalyse(sup, isb=false, delta=2, blksize=16, overlap=8)\n'
                 'out = MDegrain2(c, sup, bv1, fv1, bv2, fv2, thSAD=400)\n',
                 'sup = mv.MSuper(c, pel=2)\n'
                 'bv1 = mv.MAnalyse(sup, isb=True, delta=1, blksize=16, overlap=8)\n'
                 'fv1 = mv.MAnalyse(sup, isb=False, delta=1, blksize=16, overlap=8)\n'
                 'bv2 = mv.MAnalyse(sup, isb=True, delta=2, blksize=16, overlap=8)\n'
                 'fv2 = mv.MAnalyse(sup, isb=False, delta=2, blksize=16, overlap=8)\n'
                 'out = mv.MDegrain2(c, sup, bv1, fv1, bv2, fv2, thSAD=400)\n'),
    'degrainN': ('hd444p10',
                 'sup = MSuper(c, pel=2)\nmvm = MAnalyse(sup, multi=true, delta=3, blksize=16, overlap=8)\n'
                 'out = MDegrainN(c, sup, mvm, 3, thSAD=300)\n',
                 'sup = mv.MSuper(c, pel=2)\nmvm = mv.MAnalyse(sup, multi=True, delta=3, blksize=16, overlap=8)\n'
                 'out = mv.MDegrainN(c, sup, mvm, 3, thSAD=300)\n'),
    'flow': ('hd420p8', ANA[0] + 'out = MFlow(c, sup, fv)\n', ANA[1] + 'out = mv.MFlow(c, sup, fv)\n'),
    'flowinter': ('hd420p8', ANA[0] + 'out = MFlowInter(c, sup, bv, fv, time=50, ml=70)\n',
                  ANA[1] + 'out = mv.MFlowInter(c, sup, bv, fv, time=50, ml=70)\n'),
    'flowblur': ('hd420p8', ANA[0] + 'out = MFlowBlur(c, sup, bv, fv, blur=15)\n',
                 ANA[1] + 'out = mv.MFlowBlur(c, sup, bv, fv, blur=15)\n'),
    'flowfps': ('hd444p10', ANA[0] + 'out = MFlowFps(c, sup, bv, fv, num=60000, den=1001)\n',
                ANA[1] + 'out = mv.MFlowFps(c, sup, bv, fv, num=60000, den=1001)\n'),
    'blockfps': ('hd420p8', ANA[0] + 'out = MBlockFps(c, sup, bv, fv, num=50, den=1, mode=0)\n',
                 ANA[1] + 'out = mv.MBlockFps(c, sup, bv, fv, num=50, den=1, mode=0)\n'),
    'mask': ('hd420p8', ANA[0] + 'out = MMask(c, fv, kind=0, ml=100)\n',
             ANA[1] + 'out = mv.MMask(c, fv, kind=0, ml=100)\n'),
    'scdetection': ('hd420p8', ANA[0] + 'out = MSCDetection(c, fv)\n', ANA[1] + 'out = mv.MSCDetection(c, fv)\n'),
    'show': ('hd420p8', ANA[0] + 'out = MShow(sup, fv)\n', ANA[1] + 'out = mv.MShow(sup, fv)\n'),
    'scalevect': ('hd420p8', ANA[0] + 'out = MCompensate(c, sup, MScaleVect(fv, scale=1.0))\n',
                  ANA[1] + 'out = mv.MCompensate(c, sup, mv.MScaleVect(fv, scale=1.0))\n'),
    # temporal predictor clips: the built-in zero clip (przero_radius), pglobal_coarse, MDegrainN SkipFrame
    'predclip': ('hd420p8',
                 'sup = MSuper(c, pel=2)\n'
                 'out = MAnalyse(sup, przero_radius=2, isb=true, blksize=16, overlap=8, trymany=true, pglobal=-1000, '
                 'pglobal_coarse=0, meander=false, mt=false)\n',
                 'sup = mv.MSuper(c, pel=2)\n'
                 'out = mv.MAnalyse(sup, przero_radius=2, isb=True, blksize=16, overlap=8, trymany=True, pglobal=-1000, '
                 'pglobal_coarse=0, meander=False, mt=False)\n'),
    'skipframe': ('hd420p8',
                  'sup = MSuper(c, pel=2)\nmvm = MAnalyse(sup, multi=true, delta=2, blksize=16, overlap=8)\n'
                  'out = MDegrainN(c, sup, mvm, 2, SkipFrame=-1, thSAD=300)\n',
                  'sup = mv.MSuper(c, pel=2)\nmvm = mv.MAnalyse(sup, multi=True, delta=2, blksize=16, overlap=8)\n'
                  'out = mv.MDegrainN(c, sup, mvm, 2, SkipFrame=-1, thSAD=300)\n'),
    # MSuper edgepad (upstream 2.7.49): 1080 is not covered by 32-pixel blocks (33 rows end 24 pixels before the edge),
    # one more block row reaches into the edge padding; the super parameters travel through the bridge's VideoInfo
    'edgepad': ('hd420p8',
                'sup = MSuper(c, pel=2, edgepad=16)\nbv = MAnalyse(sup, isb=true, blksize=32)\n'
                'fv = MAnalyse(sup, isb=false, blksize=32)\nout = MDegrain1(c, sup, bv, fv, thSAD=400)\n',
                'sup = mv.MSuper(c, pel=2, edgepad=16)\nbv = mv.MAnalyse(sup, isb=True, blksize=32)\n'
                'fv = mv.MAnalyse(sup, isb=False, blksize=32)\nout = mv.MDegrain1(c, sup, bv, fv, thSAD=400)\n'),
    # MScaleVect on divide > 0 vectors (divided level stored with the length marker 0xFFFFFFFF: crashed before the fix)
    'scalevect_divide': ('hd420p8', 'sup = MSuper(c, pel=2)\nfv = MAnalyse(sup, isb=false, blksize=16, overlap=8, divide=2)\n'
                         'out = MCompensate(c, sup, MScaleVect(fv, scale=1.0))\n',
                         'sup = mv.MSuper(c, pel=2)\nfv = mv.MAnalyse(sup, isb=False, blksize=16, overlap=8, divide=2)\n'
                         'out = mv.MCompensate(c, sup, mv.MScaleVect(fv, scale=1.0))\n'),
    'scalevect_divide_vo': ('hd420p8', 'sup = MSuper(c, pel=2)\nfv = MAnalyse(sup, isb=false, blksize=16, overlap=8, divide=2)\n'
                            'out = MCompensate(c, sup, MScaleVect(fv, scale=1.0, mode=2))\n',
                            'sup = mv.MSuper(c, pel=2)\nfv = mv.MAnalyse(sup, isb=False, blksize=16, overlap=8, divide=2)\n'
                            'out = mv.MCompensate(c, sup, mv.MScaleVect(fv, scale=1.0, mode=2))\n'),
    'recalculate': ('hd420p8',
                    ANA[0] + 'sup1 = MSuper(c, pel=2, levels=1)\n'
                    'bv = MRecalculate(sup1, bv, blksize=8, overlap=4, thSAD=100)\n'
                    'out = MCompensate(c, sup, bv)\n',
                    ANA[1] + 'sup1 = mv.MSuper(c, pel=2, levels=1)\n'
                    'bv = mv.MRecalculate(sup1, bv, blksize=8, overlap=4, thSAD=100)\n'
                    'out = mv.MCompensate(c, sup, bv)\n'),
    'lin_cpu': ('uhd422p10', None, None),  # the stored Linux test chain (lin_cpu.avs / lin_cpu.vpy)
}


_CUDA_CALL = re.compile(r'(?<![\w])(MSuper|MAnalyse|MRecalculate|MFlowFps|MCompensate|MDegrain[1-6N])\(')
_GPU_ARG = re.compile(r'(^|,)\s*gpu\s*=\s*(true|false)\s*(?=,|$)')


def cuda_names(text):
    """The chains below are written with the gpu=true / gpu=false argument of the mvtools2 filters before 2026-11-02
    (one text for the GPU chain and its CPU twin); this gives the current form: a call with gpu=true becomes the Cuda*
    filter (CudaMSuper, CudaMAnalyse, ...), gpu=false is dropped."""
    out, pos = [], 0
    while True:
        m = _CUDA_CALL.search(text, pos)
        if not m:
            break
        depth, close = 0, -1
        for i in range(m.end() - 1, len(text)):
            if text[i] == '(':
                depth += 1
            elif text[i] == ')':
                depth -= 1
                if depth == 0:
                    close = i
                    break
        args = cuda_names(text[m.end():close])  # calls nested in the arguments first
        out.append(text[pos:m.start()])
        g = _GPU_ARG.search(args)
        if g:
            args = args[:g.start()] + args[g.end():]
            if g.group(1) == '':
                args = re.sub(r'^\s*,\s*', '', args)
            out.append('%s%s(%s)' % ('Cuda' if g.group(2) == 'true' else '', m.group(1), args))
        else:
            out.append(m.group(0) + args + ')')
        pos = close + 1
    out.append(text[pos:])
    return ''.join(out)


def gpu_avs(body):
    """A GPU chain in its current form: Cuda* names; the Cuda* filters return token frames, so the result goes through
    CudaDownload (which passes normal frames, e.g. a vector clip, through)."""
    body = cuda_names(body)
    return body + 'out = CudaDownload(out)\n' if 'Cuda' in body else body


def vs_body(avs):
    """The VapourSynth form of an AviSynth chain body in the subset used below: M* and CudaM* (mvtools2) calls -> mv.*,
    true / false."""
    vs = re.sub(r'\b(CudaM[A-Z]\w*)\(', r'mv.\1(', avs)
    vs = re.sub(r'\b(M[A-Z]\w*)\(', r'mv.\1(', vs)
    return re.sub(r'\bfalse\b', 'False', re.sub(r'\btrue\b', 'True', vs))


# GPU chains: lite super (MSuper gpu=true) and the GPU paths of MAnalyse, MRecalculate,
# MCompensate, MDegrain2 and MFlowFps; normal frames in and out (token frames need cudafilters' CudaUpload)
GPU_ANA = ('sup = MSuper(c, pel=2, gpu=true)\n'
           'bv = MAnalyse(sup, isb=true, blksize=16, overlap=8, gpu=true)\n'
           'fv = MAnalyse(sup, isb=false, blksize=16, overlap=8, gpu=true)\n')
GPU_CHAINS = {
    'gpu_vectors': ('hd420p8', GPU_ANA + 'out = bv\n'),
    'gpu_vectors_normalsuper': ('hd444p10', 'sup = MSuper(c, pel=2)\n'
                                'out = MAnalyse(sup, isb=false, blksize=16, overlap=8, gpu=true)\n'),
    # exhaustive search with radius > 3 (exh_runs) and 4:2:0 chroma: runs of odd vectors across x = 0 (#59 rounding)
    'gpu_vectors_exh': ('hd420p8', 'sup = MSuper(c, pel=2, gpu=true)\n'
                        'out = MAnalyse(sup, isb=true, blksize=16, overlap=8, search=3, searchparam=8, gpu=true)\n'),
    'gpu_compensate': ('hd444p10', GPU_ANA + 'out = MCompensate(c, sup, fv, gpu=true)\n'),
    'gpu_degrain2': ('hd420p8',
                     'sup = MSuper(c, pel=2, gpu=true)\n'
                     'bv1 = MAnalyse(sup, isb=true, delta=1, blksize=16, overlap=8, gpu=true)\n'
                     'fv1 = MAnalyse(sup, isb=false, delta=1, blksize=16, overlap=8, gpu=true)\n'
                     'bv2 = MAnalyse(sup, isb=true, delta=2, blksize=16, overlap=8, gpu=true)\n'
                     'fv2 = MAnalyse(sup, isb=false, delta=2, blksize=16, overlap=8, gpu=true)\n'
                     'out = MDegrain2(c, sup, bv1, fv1, bv2, fv2, thSAD=400, gpu=true)\n'),
    'gpu_recalculate': ('hd420p8', GPU_ANA + 'sup1 = MSuper(c, pel=2, levels=1, gpu=true)\n'
                        'bv = MRecalculate(sup1, bv, blksize=8, overlap=4, thSAD=100, gpu=true)\n'
                        'out = MCompensate(c, sup, bv, gpu=true)\n'),
    'gpu_flowfps': ('uhd422p10', 'sup = MSuper(c, pel=2, hpad=16, vpad=16, rfilter=4, gpu=true)\n'
                    'bv = MAnalyse(sup, isb=true, blksize=32, overlap=16, search=3, truemotion=true, chroma=true, gpu=true)\n'
                    'fv = MAnalyse(sup, isb=false, blksize=32, overlap=16, search=3, truemotion=true, chroma=true, gpu=true)\n'
                    'out = MFlowFps(c, sup, bv, fv, num=60000, den=1001, mask=2, ml=200, gpu=true)\n'),
    # odd plane sizes (959x539 chroma): the CudaMAnalyseP chain must run (it failed at frame 0 before the odd-size
    # super build) and the exact GPU chain must equal its CPU twin (baseline.py gpucpu)
    'gpu_odd_analysep': ('odd420p8', 'sup = CudaMSuper(c, pel=2)\n'
                         'bv = CudaMAnalyseP(sup, isb=true, blksize=16, overlap=8)\n'
                         'fv = CudaMAnalyseP(sup, isb=false, blksize=16, overlap=8)\n'
                         'out = MDegrain1(c, sup, bv, fv)\n'),
    'gpu_odd_exact': ('odd420p8', GPU_ANA + 'out = MCompensate(c, sup, fv, gpu=true)\n'),
    'lin_gpu': ('uhd422p10', None),  # the stored Linux GPU test chain (lin_gpu.avs / lin_gpu.vpy)
}
CPU_NAMES = list(CHAINS)
# the chain texts as written (gpu= form), for baseline.py's CPU twins
RAW_BODIES = {}
for _name, (_src, _body) in GPU_CHAINS.items():
    RAW_BODIES[_name] = _body
    CHAINS[_name] = (_src, _body, None)  # bodies set below, after cf_vs_body

# cudafilters chains (libcudafilters.so next to libmvtools2.so; namespace cuda as `cf`): token frames from CudaUpload
# through GPU filters to CudaDownload. Under VapourSynth the CPU fallbacks that are AviSynth core filters are strict
# stand-ins (the GPU path must run; a fallback frame is an error), so without a GPU library these chains fail under VS.
# Bodies in AviSynth form; Cuda* -> cf.Cuda*, M* -> mv.M*, REV(x) -> Reverse(x) / core.std.Reverse(x).
CF_CHAINS = {
    'cf_roundtrip': ('uhd422p10', 'out = CudaDownload(CudaUpload(c))\n'),
    'cf_merge': ('hd420p8', 'out = CudaDownload(CudaMerge(CudaUpload(c), CudaUpload(REV(c)), weight=0.3))\n'),
    'cf_merge_avg': ('hd444p10', 'out = CudaDownload(CudaMerge(CudaUpload(c), CudaUpload(REV(c))))\n'),
    'cf_mergeluma': ('uhd422p10', 'out = CudaDownload(CudaMergeLuma(CudaUpload(c), CudaUpload(REV(c)), weight=0.7))\n'),
    'cf_mergechroma': ('hd420p8', 'out = CudaDownload(CudaMergeChroma(CudaUpload(c), CudaUpload(REV(c)), weight=0.6))\n'),
    'cf_degrain2': ('hd420p8',
                    'u = CudaUpload(c)\n'
                    'sup = MSuper(u, pel=2, gpu=true)\n'
                    'bv1 = MAnalyse(sup, isb=true, delta=1, blksize=16, overlap=8, gpu=true)\n'
                    'fv1 = MAnalyse(sup, isb=false, delta=1, blksize=16, overlap=8, gpu=true)\n'
                    'bv2 = MAnalyse(sup, isb=true, delta=2, blksize=16, overlap=8, gpu=true)\n'
                    'fv2 = MAnalyse(sup, isb=false, delta=2, blksize=16, overlap=8, gpu=true)\n'
                    'out = CudaDownload(MDegrain2(u, sup, bv1, fv1, bv2, fv2, thSAD=400, gpu=true))\n'),
    'cf_flowfps_merge': ('uhd422p10',
                         'u = CudaUpload(c)\n'
                         'sup = MSuper(u, pel=2, hpad=16, vpad=16, gpu=true)\n'
                         'bv = MAnalyse(sup, isb=true, blksize=32, overlap=16, gpu=true)\n'
                         'fv = MAnalyse(sup, isb=false, blksize=32, overlap=16, gpu=true)\n'
                         'f = MFlowFps(u, sup, bv, fv, num=60000, den=1001, gpu=true)\n'
                         'out = CudaDownload(CudaMerge(f, CudaUpload(REV(MFlowFps(c, MSuper(c, pel=2, hpad=16, vpad=16), '
                         'MAnalyse(MSuper(c, pel=2, hpad=16, vpad=16), isb=true, blksize=32, overlap=16), '
                         'MAnalyse(MSuper(c, pel=2, hpad=16, vpad=16), isb=false, blksize=32, overlap=16), '
                         'num=60000, den=1001))), weight=0.4))\n'),
    # cudafilters whose CPU fallback exists in Linux AviSynth+ (VS: the bridge's stand-ins; the others: cf_chains.py)
    # BFF(x): AssumeBFF in AviSynth+ (avsmd5's RawSource has no parity: Bob crashes in C_VideoFilter::GetParity),
    # nothing in VS (the bridge reports BFF for VS clips)
    'cf_bob': ('hd420p8', 'out = CudaDownload(CudaBob(CudaUpload(BFF(c)), 0.0, 0.5))\n'),
    'cf_bob_h': ('uhd422p10', 'out = CudaDownload(CudaBob(CudaUpload(BFF(c)), height=1080))\n'),
    'cf_tsoften': ('hd444p10', 'out = CudaDownload(CudaTemporalSoften(CudaUpload(c), 2, 4, 8, scenechange=15, mode=2))\n'),
    'cf_gauss': ('hd420p8', 'out = CudaDownload(CudaGaussResize(CudaUpload(c), 1280, 720, p=5.0))\n'),
    'cf_bilinear': ('hd444p10', 'out = CudaDownload(CudaBilinearResize(CudaUpload(c), 960, 540, src_left=2.5))\n'),
    'cf_spline36': ('hd420p8', 'out = CudaDownload(CudaSpline36Resize(CudaUpload(c), 1280, 720, src_top=0.5))\n'),
    'cf_sinpower': ('uhd422p10', 'out = CudaDownload(CudaSinPowerResize(CudaUpload(c), 1920, 1080, p=3.0))\n'),
    'cf_lanczos_up': ('hd444p10', 'out = CudaDownload(CudaLanczosResize(c, 2560, 1440, taps=4))\n'),
    'cf_userdefined2': ('hd420p8', 'out = CudaDownload(CudaUserDefined2Resize(CudaUpload(c), 960, 540))\n'),
    'cf_binomial0': ('hd420p8', 'out = CudaDownload(CudaQtgmcBinomial0(CudaUpload(c)))\n'),
    # NVOFA vectors (deterministic run to run); needs NVOFA (Turing or newer): without it CudaNVOFAnalyse stops at creation
    'cf_nvof': ('uhd422p10', 'sup = MSuper(c, pel=2, hpad=16, vpad=16, levels=1)\n'
                             'bv = CudaNVOFAnalyse(c, isb=true, blksize=16, overlap=8, pel=2)\n'
                             'fv = CudaNVOFAnalyse(c, isb=false, blksize=16, overlap=8, pel=2)\n'
                             'out = MFlowFps(c, sup, bv, fv, num=60000, den=1001)\n'),
    'cf_nvof_degrain': ('hd420p8', 'u = CudaUpload(c)\n'
                                   'sup = MSuper(c, pel=2, hpad=16, vpad=16)\n'
                                   'bv = CudaNVOFAnalyse(u, isb=true, blksize=16, overlap=8, pel=2)\n'
                                   'fv = CudaNVOFAnalyse(u, isb=false, blksize=16, overlap=8, pel=2)\n'
                                   'out = MDegrain1(c, sup, bv, fv, thSAD=400)\n'),
    # planar RGB: the bridge maps AviSynth's G, B, R planes to VS's R, G, B
    # (CudaDownload passes normal frames of any format through; CudaUpload has no RGB format and stops at creation)
    'cf_rgb_roundtrip': ('hdrgbp10', 'out = CudaDownload(c)\n'),
    'cf_rgb_super': ('hdrgbp10', 'out = MSuper(c, pel=2)\n'),
}


def cf_vs_body(avs):
    """vs_body, plus the cudafilters calls (Cuda* other than mvtools2's CudaM*) -> cf.*"""
    vs = re.sub(r'\bBFF\(', '(', re.sub(r'\bREV\(', 'core.std.Reverse(', vs_body(avs)))
    return re.sub(r'(?<![\w.])(Cuda\w*)\(', r'cf.\1(', vs)


for _name, (_src, _body) in GPU_CHAINS.items():
    if _body is not None:
        _avs = gpu_avs(_body)
        CHAINS[_name] = (_src, _avs, cf_vs_body(_avs))
for _name, (_src, _body) in CF_CHAINS.items():
    RAW_BODIES[_name] = _body
    _avs = cuda_names(_body)
    CHAINS[_name] = (_src, _avs.replace('REV(', 'Reverse(').replace('BFF(', 'AssumeBFF('), cf_vs_body(_avs))


def needs_cudafilters(name):
    """cudafilters must be loaded: a cudafilters chain, or a GPU chain that ends with CudaDownload"""
    body = CHAINS[name][1]
    return name in CF_CHAINS or (body is not None and re.search(r'(?<![\w])Cuda(?!M[A-Z])\w*\(', body) is not None)


def lin_avs(plugins, src, gpu):
    """the Linux test chain (LIN_AVS) in its current form"""
    return cuda_names(LIN_AVS.format(plugins=plugins, mvtools2=lib_name('mvtools2'), src=src,
                                     gpu='true' if gpu else 'false'))


def write(path, text):
    with open(path, 'w') as fh:
        fh.write(text)


# chains that also run without SrcBuffer: the plain sources and one motion search per backend
DIRECT = {'cpu': ('source', 'source_420', 'source_uhd', 'degrain2'), 'gpu': ('gpu_vectors',)}


def run_chain(name):
    name, _, direct = name.partition(':')
    src, avs_body, vs_body = CHAINS[name]
    avs_src, vs_src = SOURCES[src]
    if direct and BUFFER:
        avs_src = avs_src.replace(BUFFER, '')
    avs = os.path.join(TMP, 'vsb_%s.avs' % name)
    vpy = os.path.join(TMP, 'vsb_%s.vpy' % name)
    pre = avs_plugins()
    if avs_body is None:
        stored = os.path.expanduser('~/build/test/%s.avs' % name)
        if not WIN and os.path.exists(stored):
            avs_text = cuda_names(open(stored).read().replace(os.path.expanduser('~/build/test/plugins'), PLUGINS))
        else:
            avs_text = pre + lin_avs(PLUGINS, avs_src, name == 'lin_gpu')
        write(avs, avs_text)
        vpy = os.path.join(HERE, '%s.vpy' % name)
    else:
        cf = needs_cudafilters(name)
        write(avs, '%sLoadPlugin("%s/%s")\n%sc = %s\n%sreturn out\n'
              % (pre, PLUGINS, lib_name('mvtools2'),
                 'LoadPlugin("%s/%s")\n' % (PLUGINS, lib_name('cudafilters')) if cf else '', avs_src, avs_body))
        write(vpy, 'import vapoursynth as vs\nfrom vstest import core, load_mvtools, load_cudafilters, raw_source\n'
                   'load_mvtools()\n%smv = core.mvpf\nc = %s\n%sout.set_output()\n'
              % ('load_cudafilters()\ncf = core.cuda\n' if cf else '', vs_src, vs_body))
    a_md5, v_md5 = avs[:-4] + '.avs.md5', vpy.replace('.vpy', '') + '.vs.md5'
    if avs_body is None:
        v_md5 = os.path.join(TMP, 'vsb_%s.vs.md5' % name)
    env = dict(os.environ, MVPF_PLUGIN_DIR=PLUGINS, MVPF_RAW=os.environ.get('MVPF_RAW', '%s/%s' % (CLIPS, RAW['uhd422p10'][0])))
    if not any(os.path.exists(os.path.join(PLUGINS, lib_name(n))) for n in ('mvtools_gpu', 'mvtools_cuda')):
        env['CUDA_CPU_FALLBACK'] = '1'  # no GPU library: the Cuda* filters run their CPU code in both hosts
    t0 = time.time()
    acmd = [sys.executable, AVSMD5] if AVSMD5.endswith('.py') else [AVSMD5]
    if WIN:  # AviSynth+ on Windows leaves the unused vector-header bytes uninitialised (avsmd5.py)
        env['AVSMD5_ZERO_VECTOR_HEADER'] = '1'
    a = subprocess.run(acmd + [avs, a_md5], capture_output=True, text=True, env=env)
    t1 = time.time()
    cmd = [sys.executable, os.path.join(HERE, 'vsmd5.py'), vpy, v_md5]
    if os.environ.get('MVPF_THREADS'):
        cmd.append(os.environ['MVPF_THREADS'])
    v = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=HERE)
    t2 = time.time()
    if a.returncode or v.returncode:
        return 'ERROR', 'avs: %s | vs: %s' % (a.stderr.strip()[-300:], v.stderr.strip()[-300:]), t1 - t0, t2 - t1
    al = open(a_md5).read().splitlines()[3:]
    vl = open(v_md5).read().splitlines()[3:]
    if al == vl:
        return 'same', '%d frames' % len(al), t1 - t0, t2 - t1
    diff = sum(1 for x, y in zip(al, vl) if x != y) + abs(len(al) - len(vl))
    first = next((i for i, (x, y) in enumerate(zip(al, vl)) if x != y), min(len(al), len(vl)))
    return 'DIFF', '%d of %d lines differ, first at line %d' % (diff, max(len(al), len(vl)), first), t1 - t0, t2 - t1


def make_mkv():
    """Windows: the lossless FFV1 copies of the raw inputs for the AviSynth side (ffmpeg on the PATH)."""
    for f, w, h, _, _, pix in RAW.values():
        src = os.path.join(CLIPS, f)
        dst = src[:-4] + '.mkv'
        if os.path.exists(dst):
            continue
        subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', pix,
                        '-s', '%dx%d' % (w, h), '-r', '30000/1001', '-i', src, '-c:v', 'ffv1', '-level', '3',
                        '-slices', '16', dst], check=True)
        print(dst)


def main():
    if sys.argv[1:] == ['mkv']:
        make_mkv()
        return 0
    names = []
    for a in sys.argv[1:] or ['cpu', 'gpu']:
        names += CPU_NAMES if a == 'cpu' else list(GPU_CHAINS) if a == 'gpu' else list(CF_CHAINS) if a == 'cf' else [a]
        names += [n + ':direct' for n in DIRECT.get(a, ())] if BUFFER else []
    bad = 0
    for name in names:
        status, info, ta, tv = run_chain(name)
        bad += status != 'same'
        print('%-20s %-5s avs %6.2f s  vs %6.2f s  %s' % (name, status, ta, tv, info), flush=True)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
