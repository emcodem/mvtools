"""Makes QTGMC_gpu.avsi from QTGMC.avsi 3.395s mod of the Community branch of https://github.com/realfinder/AVS-Stuff
(`avs 2.6 and up/QTGMC.avsi`, commit 0134248: QTGMC 3.394s with the luma-only search clip of pull request #222; it
needs `avs 2.5 and up/Zs_RF_Shared.avsi` V1.166 or newer for sh_isy / sh_ConvertToY / sh_CombineLC; the older
3.393s / 3.394s fail the srchy_combine pattern): the motion
analysis (MSuper of the search clip, MAnalyse, MRecalculate) goes through wrappers that call the Cuda* filters of
mvtools2 with QTGMC_gpu, the CPU filters without.

python -I make_qtgmc_gpu.py source.avsi dest.avsi

The source is read only. The global QTGMC_gpu (default false) is declared at the top of the copy; set
`global QTGMC_gpu = true` after Import to run everything on the GPU (QTGMC_gpu_search, QTGMC_gpu_edi, QTGMC_gpu_out follow it
unless the script sets one of them to false). A Cuda* filter that cannot run on the GPU stops with an
error unless `global cuda_cpu_fallback = true` (then it runs on the CPU). The other mvtools calls of QTGMC are
untouched; the GPU output side (QTGMC_gpu_out) replaces them as a whole. With every GPU switch off the copy is the
stock CPU QTGMC (unless the script sets `global QTGMC_cpu_wave = true`: then the CPU MAnalyse runs meander=false,
mt=false, the CPU twin of the GPU wavefront search CudaMAnalyse, for md5 checks); its analysis wrappers pass
every MAnalyse / MRecalculate argument by name, which needs mvtools2 2.7.48 or newer (this fork or the stock one).

Every pattern must match as often as expected, else the script stops: a pattern that misses silently would leave that
part on the CPU. The line ends of the source (CRLF or LF) are kept.
"""
import re
import sys

def main():
    if len(sys.argv) != 3:
        sys.exit('usage: python -I make_qtgmc_gpu.py source.avsi dest.avsi')
    src, dst = sys.argv[1], sys.argv[2]
    raw = open(src, 'rb').read()
    text = raw.decode('latin-1')
    crlf = '\r\n' in text
    text = text.replace('\r\n', '\n')
    n = {}

    def sub(name, pattern, repl, expect, flags=0):
        nonlocal text
        text, k = re.subn(pattern, repl, text, flags=flags)
        n[name] = k
        if k != expect:
            sys.exit('pattern %s: %d replacements, expected %d (QTGMC version changed?)' % (name, k, expect))

    # the analysis calls go through QTGMC_MSuper / QTGMC_MAnalyse / QTGMC_MRecalculate (defined at the end): CudaMSuper /
    # CudaMAnalyse / CudaMRecalculate with QTGMC_gpu, else the CPU filters; same arguments
    # (MAnalyse with the GPU: always meander=false, the wavefront search; the slice search, meander=true, gave the stock
    # result but is not offered for QTGMC any more)
    # 3.39x: the calls are on srchClip_us / srchSuper_us (MEus) and MAnalyse / MRecalculate sit inside eval strings, which
    # run in QTGMC's scope; 1 MSuper line with 2 calls, 12 MAnalyse, 24 MRecalculate (RefineMotion, RefineMotion2) + 2
    # for ShutterBlur
    sub('msuper', r'\b(srchClip(?:_us)?)\.MSuper\(', r'\1.QTGMC_MSuper(', 2)
    # the MAnalyse calls also pass the plain search clip and the geometry of the super clip (nv_*): QTGMC_gpu_nvof makes
    # the vectors with CudaNVOFAnalyse, which takes the plain clip, instead of searching the super clip
    sub('manalyse', r'\b(srchSuper(?:_us)?)\.MAnalyse\(',
        lambda m: m.group(1) + '.QTGMC_MAnalyse( nv_clip=' + ('srchClip_us' if m.group(1).endswith('_us') else 'srchClip')
        + ', nv_pel=(MEus) ? 1 : SubPel, nv_hpad=hpad*SubPel_us, nv_vpad=vpad*SubPel_us, ', 12)
    sub('mrecalc', r'\b(srchSuper(?:_us)?)\.MRecalculate\(', r'\1.QTGMC_MRecalculate(', 26)

    # GPU search clip (cudafilters.dll): bob, temporal soften, merges,
    # KeepOnlyBobShimmerFixes, RemoveGrain 12, Gauss / Bilinear resize, the SrchClipPP 3 mt_lutxy pair as Cuda* filters,
    # bit-exact; for every preset's pre-filter (TR0 0..2, SrchClipPP 0..3, with or without chroma motion), 4:2:2 / 4:4:4 /
    # Y input, 4:2:0 without chroma motion (with it, Slower / Very Slow / Placebo differ from the CPU chain; cause not found
    # yet), 8 to 16 bit (a stage without a GPU path at a bit depth stops with an error naming it, or runs its CPU
    # filter with global cuda_cpu_fallback = true). Not with PhosphorSoft (reduceflicker + Overlay) or xflateMaTo with
    # Rep0 (mt_inflate / mt_deflate in the repair); with MEus the search clip is downloaded (the upsizing LanczosResize runs on the CPU)
    # (3.395s mod: without ChromaMotion the CPU chain runs on the luma of the bob (srchY, sh_ConvertToY) and is recombined
    # with the bob chroma by sh_CombineLC (CombinePlanes on AviSynth+) before MSuper.) The GPU chain does the same where
    # srchY holds: CudaExtractY of the GPU bob, the chain on that Y clip, CudaCombinePlanes with the bob chroma before
    # CudaMSuper (MSuper of a Y clip would build other hierarchical levels); the CPU sh_CombineLC lines are skipped for it.
    sub('srchclip_gpu', r'(\n\tsrchClip    = srchcheck         \? srchClip : \\\n(?:[^\n]*\\\n)*[^\n]*\n)',
        lambda m: m.group(1) + '\tQTGMC_gpuSrch = QTGMC_gpu_use_search() && !srchcheck && InputType == 0 && UseEdiExt == 0 && TR0 >= 0 && TR0 <= 2 \\\n'
        '\t               && SrchClipPP >= 0 && SrchClipPP <= 3 && !yuy2 && !Border && !tv_range \\\n'
        '\t               && !(Is420(planarClip) && ChromaMotion) && !CRTSoft && !(xflateMaTo && Rep0 > 0)\n'
        '\tsrchClip    = QTGMC_gpuSrch \\\n'
        '\t               ? QTGMC_gpu_srchclip( QTGMC_gpu_in, TR0, Rep0, SrchClipPP, ChromaMotion, RepChroma, w, h, epsilon, \\\n'
        '\t               !QTGMC_gpu_tokens || MEus || ProgSADMask > 0.0 || (ShutterBlur > 0 && SBlurLimit > 0) || (sbpc > 8 && FastMA), srchY ) : srchClip\n', 1)
    # the luma-only recombine (srchFmt / sh_CombineLC, both lines) only for the CPU search clip (the GPU one recombines itself)
    sub('srchy_combine', r'(\n\tsrch(?:Fmt|Clip) +=) srchY \?', r'\1 srchY && !QTGMC_gpuSrch ?', 2)
    # NNEDI3 interpolation (both calls) through QTGMC_gpu_nnedi3: CudaNNEDI3 (bit-exact port of plugins_JPSDR nnedi3, falls
    # back to the plugin itself where it is not exact) with QTGMC_gpu_edi. It reads the shared upload of the input
    # (QTGMC_gpu_in, below) where QTGMC_Interpolate gets the plain input (gpuInUse)
    sub('nnedi3', r'Input\.NNEDI3\(', '(gpuInUse && QTGMC_gpu_use_edi() ? gpuIn : Input).QTGMC_gpu_nnedi3(', 2)
    sub('interp_args', r'(function QTGMC_Interpolate\( clip Input, [^\n]*clip "Fallback", \\\n\s*string "ChromaEdi")( \)\n\{\n)',
        lambda m: m.group(1) + ', clip "gpuIn", bool "gpuInUse"' + m.group(2)
        + '\tgpuIn = Default( gpuIn, Input )\n\tgpuInUse = Default( gpuInUse, false )\n', 1)
    sub('interp_call', r'QTGMC_Interpolate\( ediInput, InputType, EdiMode, NNSize, NNeurons, EdiQual, EdiMaxD, EdiThreads, pscrn, bobbed, ChromaEdi \)',
        lambda m: 'QTGMC_Interpolate( ediInput, InputType, EdiMode, NNSize, NNeurons, EdiQual, EdiMaxD, EdiThreads, pscrn, bobbed, ChromaEdi, \\\n'
        '\t                         gpuIn=QTGMC_gpu_in, gpuInUse=QTGMC_gpu_in_ok && NoiseProcess != 1 )', 1)
    # The input uploaded once for every GPU filter that reads it (CudaBob of the search clip, CudaNNEDI3): each of them
    # would otherwise upload the source frame itself, for each of the two output frames made from it. Only where the
    # input is the plain clip both read (InputType 0, no Border, not YUY2) and CudaUpload takes the format (planar Y / YUV
    # up to 16 bit, at least 68 bytes wide: Width >= 68).
    sub('gpu_in', r'(\n\tplanarClip = yuy2 \? clip\.nonyuy2clipin\(true\) : clip\n)',
        lambda m: m.group(1) + '\tQTGMC_gpu_in_ok = (QTGMC_gpu_use_search() || QTGMC_gpu_use_edi()) && InputType == 0 && !Border && !yuy2 \\\n'
        '\t                  && (Is420(Input) || Is422(Input) || Is444(Input) || IsY(Input)) && BitsPerComponent(Input) <= 16 && Width(Input) >= 68\n'
        '\tQTGMC_gpu_in = QTGMC_gpu_in_ok ? Input.CudaUpload() : Input\n', 1)

    # GPU output side: with QTGMC_gpu_out, for the structures it reproduces
    # (every preset's defaults: TR1 0..2, TR2 0..3, SMode 0..2 incl. Precise, SLMode 0 / 2 with SLRad 1 / 3, Sbb 0..3,
    # SubPel 1 / 2, grain / noise restore of a CPU-made noise clip), edi -> MSuper -> MCompensate -> MDegrain -> resharp ->
    # limit -> back blend -> MDegrain -> KeepOnlyBobShimmerFixes -> noise runs on the GPU; addNoise2 is that result,
    # downloaded. The CPU definitions in between are still built but never asked for frames. An interpolation other than
    # the GPU NNEDI3 is made on the CPU and uploaded.
    sub('gpu_out_flag', r'(\n\tedi1 = defined\(EdiExt\))',
        lambda m: '\n\tQTGMC_gpuOut = QTGMC_gpu_use_out() && !yuy2 && InputType == 0 && !defined(EdiExt) && ChromaEdi == "" \\\n'
        '\t               && TR1 <= 2 && TR2 <= 3 && Rep1 == 0 && SourceMatch == 0 && Lossless == 0 && SMode <= 2 && SVThin <= 0.0 && Sbb <= 3 \\\n'
        '\t               && (SLMode == 0 || SLMode == 2) && !lsb && !n16 && SubPel <= 2 && SubPelInterp == 2 && ProgSADMask <= 0.0 \\\n'
        '\t               && !(xflateMaTo && Rep2 > 0)\n'
        '\t# QTGMC_gpuMem is not read: FrameMemNeed is called for its side effect (SetMemoryMax)\n'
        '\tQTGMC_gpuMem = QTGMC_gpu && !QTGMC_gpu_mem_counted ? FrameMemNeed( Input, 0, 0, 80.0 * QTGMC_gpu_mem_threads ) : 0\n'
        '\tglobal QTGMC_gpu_edi_token = QTGMC_gpuOut && QTGMC_gpu_use_edi() && EdiMode == "NNEDI3"' + m.group(1), 1)
    sub('gpu_out_addnoise2', r'(\n\taddNoise2 = \(NoiseRestore <= 0\.0\) \? lossed2 : \\\n[^\n]*\n)',
        lambda m: m.group(1) + '\tglobal QTGMC_gpu_edi_token = false\n'
        '\taddNoise2 = QTGMC_gpuOut ? QTGMC_gpu_outside( edi, bVec1, fVec1, bVec2, fVec2, bVec3, fVec3, SubPel, SubPelInterp, hpad, vpad, \\\n'
        '\t                                              ThSCD1, ThSCD2, ThSAD1, ThSAD2, TR1, TR2, SMode, Precise, SLMode, SLRad, Sbb, \\\n'
        '\t                                              "x x y - "+ string(sharpAdj) + " * +", rgBlur, Sovs, Rep2, RepChroma, finalNoise, \\\n'
        '\t                                              "x " + noiseCentre + " scalef - " + string(GrainRestore) + " * range_half +", \\\n'
        '\t                                              "x " + noiseCentre + " scalef - " + string(NoiseRestore) + " * range_half +", \\\n'
        '\t                                              GrainRestore, NoiseRestore, CNmt1, CNmt2, w+epsilon, h+epsilon ) : addNoise2\n'
        # QTGMC_gpu_out_tokens: the device frames are returned as they are where nothing after this point reads pixels
        # (shutter blur, the Border crop, ShowNoise, the TV-range limiter and ShowSettings do; SelectEvery and the
        # property changes do not); else, and always without the option, they are downloaded here as before
        '\tQTGMC_gpuTokOut = QTGMC_gpuOut && QTGMC_gpu_out_tokens && ShutterBlur == 0 && !Border && ShowNoise == 0.0 \\\n'
        '\t                  && !keep_tv_range && !ShowSettings\n'
        '\taddNoise2 = QTGMC_gpuOut && !QTGMC_gpuTokOut ? addNoise2.CudaDownload() : addNoise2\n', 1)
    text = ('global QTGMC_gpu = false # set to true after Import: the whole QTGMC chain runs on the GPU (search clip, motion analysis, NNEDI3, output side)\n'
            'global QTGMC_gpu_nvof = false # with QTGMC_gpu: MAnalyse vectors from the optical flow accelerator (CudaNVOFAnalyse, not bit-exact; MRecalculate refines them); pel 4 and GPUs without NVOFA use the exact search\n'
            'global QTGMC_gpu_nvof_preset = 2 # with QTGMC_gpu_nvof: 1 fast, 2 medium, 3 slow\n'
            'global QTGMC_gpu_nvenc = false # with QTGMC_gpu: MAnalyse vectors from the video encoder (CudaNVENCAnalyse of nvencmv.dll, not bit-exact); pel 4 and GPUs without NVENC ME use the exact search; QTGMC_gpu_nvof wins when both are set\n'
            'global QTGMC_gpu_nvenc_args = "" # with QTGMC_gpu_nvenc: further CudaNVENCAnalyse arguments, e.g. """, channels="yuv", qp=20"""\n'
            '# QTGMC_searchp (not declared here): the motion search. Unset it follows QTGMC_gpu: with the GPU the vectors come from the hierarchical tile search CudaMAnalyseP, else from MAnalyse. global QTGMC_searchp = false after Import makes the GPU use the classic CudaMAnalyse; true needs QTGMC_gpu = true (the tile search has no CPU version, else an error). CudaMAnalyseP: blksize 16 / overlap 8 or blksize 32 / overlap 16 or 8, pel 1, 2 or 4, DCT 0 or 5 .. 10 (5 SATD, 6 .. 10 SAD and SATD mixed; DCT 1 .. 4: an error), every search and search_coarse type (0..7), ChromaMotion with 4:2:0 / 4:2:2 clips (every QTGMC preset: Placebo .. Draft)\n'
            '# QTGMC_gpu_search, QTGMC_gpu_edi, QTGMC_gpu_out (not declared here): each part follows QTGMC_gpu unless the script sets it to false after Import\n'
            '#   _search: the search clip by cudafilters.dll (needs LoadPlugin of it); _edi: NNEDI3 by CudaNNEDI3; _out: the output side (MCompensate, MDegrain, resharp, limits, back blend, repair, noise restore)\n'
            'global QTGMC_gpu_tokens = true # with the GPU search clip: it stays on the device, MSuper / MAnalyse read it there\n'
            'global QTGMC_gpu_out_tokens = false # with the GPU output side: QTGMC returns token frames (device frames for the Cuda* filters; CudaDownload makes normal frames) where the output side ran on the GPU and nothing after it reads pixels (no ShutterBlur, Border, ShowNoise, keep_tv_range, ShowSettings); else normal frames, as always without it\n'
            'global QTGMC_gpu_edi_token = false # internal: the interpolated clip stays on the device (set by QTGMC for the GPU output side)\n'
            '# AviSynth\'s frame cache (SetMemoryMax; default a quarter of the RAM, at most 4096 MB) must hold the frames in flight of a\n'
            '# GPU chain, else frames are freed and allocated again all the time (thousands of page faults per frame; two HD QTGMC\n'
            '# chains 32 instead of 670 fps). With QTGMC_gpu each QTGMC call adds 80 frames of its frame size per thread (measured:\n'
            '# about 74 for Preset Slow at HD) to one total for the whole script; a larger value set by the script stays.\n'
            '# QTGMC does not know the Prefetch of the script that follows it: QTGMC_gpu_mem_threads is the assumed thread count.\n'
            'global QTGMC_gpu_mem_threads = 10\n'
            'global QTGMC_gpu_mem_counted = false # internal: set by a caller that already added the need of its whole chain (UConvertClip)\n'
            'global frame_mem_need_mb = VarExist("frame_mem_need_mb") ? frame_mem_need_mb : 0 # the total of every FrameMemNeed call\n'
            + text)
    # the analysis wrappers: every parameter of the mvtools2 filter, passed on by name (an argument the caller leaves out
    # stays undefined and the filter takes its default)
    sup_p = ['hpad i', 'vpad i', 'pel i', 'levels i', 'chroma b', 'sharp i', 'rfilter i', 'pelclip c', 'isse b', 'planar b', 'mt b']
    ana_p = ['blksize i', 'blksizeV i', 'levels i', 'search i', 'searchparam i', 'pelsearch i', 'isb b', 'lambda i', 'chroma b',
             'delta i', 'truemotion b', 'lsad i', 'plevel i', 'global b', 'pnew i', 'pzero i', 'pglobal i', 'overlap i', 'overlapV i',
             'outfile s', 'dct i', 'divide i', 'sadx264 i', 'badSAD i', 'badrange i', 'isse b', 'meander b', 'temporal b', 'trymany b',
             'multi b', 'mt b', 'scaleCSAD i', 'search_coarse i', 'trymanyall b']
    rec_p = ['thsad i', 'smooth i', 'blksize i', 'blksizeV i', 'search i', 'searchparam i', 'lambda i', 'chroma b', 'truemotion b',
             'pnew i', 'overlap i', 'overlapV i', 'outfile s', 'dct i', 'divide i', 'sadx264 i', 'isse b', 'meander b', 'tr i', 'mt b',
             'scaleCSAD i']
    types = {'i': 'int', 'b': 'bool', 's': 'string', 'c': 'clip'}

    def nvof_wrapper(params):
        # QTGMC_MAnalyse: as wrapper() plus nv_clip / nv_pel / nv_hpad / nv_vpad, which only the NVOFA branch reads
        decl = ', '.join('%s "%s"' % (types[p.split()[1]], p.split()[0]) for p in params)

        def call(fn, extra):
            return 'c.%s( %s )' % (fn, ', '.join('%s=%s' % (p.split()[0], extra.get(p.split()[0], p.split()[0])) for p in params))
        # the search arguments as QTGMC gives them to MAnalyse (the ones QTGMC leaves out stay undefined: the filter's defaults, which are MAnalyse's)
        pp = ['isb', 'delta', 'blksize', 'overlap', 'lambda', 'lsad', 'pnew', 'pzero', 'pglobal', 'global', 'plevel',
              'search', 'searchparam', 'pelsearch', 'search_coarse', 'badSAD', 'badrange', 'truemotion', 'levels', 'divide', 'dct', 'temporal', 'trymany']

        def pcall(fn):
            return 'c.%s( %s, chroma=chroma, scaleCSAD=scaleCSAD )' % (fn, ', '.join('%s=%s' % (q, q) for q in pp))

        nv = ('nv_clip.CudaNVOFAnalyse( isb=isb, delta=delta, blksize=blksize, blksizeV=blksizeV, overlap=overlap, overlapV=overlapV, '
              'pel=nv_pel, hpad=nv_hpad, vpad=nv_vpad, chroma=chroma, preset=QTGMC_gpu_nvof_preset )')
        ne = ('Eval("nv_clip.CudaNVENCAnalyse( isb=isb, delta=delta, blksize=blksize, blksizeV=blksizeV, overlap=overlap, '
              'overlapV=overlapV, pel=nv_pel, hpad=nv_hpad, vpad=nv_vpad, chroma=chroma" + QTGMC_gpu_nvenc_args + " )")')
        return ('function QTGMC_MAnalyse( clip c, clip "nv_clip", int "nv_pel", int "nv_hpad", int "nv_vpad", %s )\n{\n'
                '\tnvof = QTGMC_gpu && QTGMC_gpu_nvof && IsClip(nv_clip) && nv_pel <= 2 \\\n'
                '\t       && FunctionExists("CudaNVOFAvailable") && CudaNVOFAvailable()\n'
                '\tnvenc = !nvof && QTGMC_gpu && QTGMC_gpu_nvenc && IsClip(nv_clip) && nv_pel <= 2 \\\n'
                '\t       && FunctionExists("CudaNVENCAvailable") && CudaNVENCAvailable()\n'
                '\tsp = VarExist("QTGMC_searchp") ? QTGMC_searchp : QTGMC_gpu\n'
                '\tAssert(!sp || QTGMC_gpu, \\\n\t       "QTGMC: QTGMC_searchp = true needs the GPU (QTGMC_gpu = true): the new search has no CPU version")\n'
                # the tile search takes only the arguments in pp (+ chroma, scaleCSAD; mt / isse / meander only change
                # how the CPU filter runs); the others would be dropped without a word
                '\tAssert(nvof || nvenc || !sp || !(Defined(blksizeV) || Defined(overlapV) || Defined(outfile) || Defined(sadx264) \\\n'
                '\t       || Defined(multi) || Defined(trymanyall)), "QTGMC: the GPU tile search (CudaMAnalyseP) does not take blksizeV, " \\\n'
                '\t       + "overlapV, outfile, sadx264, multi or trymanyall; set global QTGMC_searchp = false for CudaMAnalyse")\n'
                '\treturn nvof ? %s \\\n\t     : nvenc ? %s \\\n\t             : sp ? %s \\\n'
                '\t             : QTGMC_gpu ? %s \\\n'
                '\t                       : QTGMC_cpu_wave_on() ? %s \\\n'
                '\t                                             : %s\n}\n'
                % (decl, nv, ne, pcall('CudaMAnalyseP'),
                   call('CudaMAnalyse', {'meander': 'QTGMC_gpu_wave_only()'}),
                   call('MAnalyse', {'meander': 'false', 'mt': 'false'}), call('MAnalyse', {})))

    def wrapper(name, clips, params):
        decl = ', '.join('%s "%s"' % (types[p.split()[1]], p.split()[0]) for p in params)
        def call(fn, extra):
            args = ', '.join('%s=%s' % (p.split()[0], extra.get(p.split()[0], p.split()[0])) for p in params)
            return 'c.%s( %s%s )' % (fn, ''.join(x + ', ' for x in clips[1:]), args)
        cdecl = ', '.join(['clip c'] + ['clip ' + x for x in clips[1:]])
        return ('function QTGMC_%s( %s, %s )\n{\n\treturn QTGMC_gpu ? %s \\\n\t                 : %s\n}\n'
                % (name, cdecl, decl, call('Cuda' + name, {}), call(name, {})))
    text += ('\n\n# A GPU part is on with QTGMC_gpu unless the script set its switch (global QTGMC_gpu_search / _edi / _out) to false\n'
             'function QTGMC_gpu_use_search()\n{\n\ton = QTGMC_gpu && (VarExist("QTGMC_gpu_search") ? QTGMC_gpu_search : true)\n'
             '\tAssert(!on || FunctionExists("CudaUpload"), "QTGMC: the GPU search clip (QTGMC_gpu = true) needs cudafilters.dll (LoadPlugin it); set global QTGMC_gpu_search = false to make the search clip on the CPU")\n'
             '\treturn on\n}\n'
             'function QTGMC_gpu_use_edi()\n{\n\ton = QTGMC_gpu && (VarExist("QTGMC_gpu_edi") ? QTGMC_gpu_edi : true)\n'
             '\tAssert(!on || FunctionExists("CudaNNEDI3"), "QTGMC: the GPU NNEDI3 (QTGMC_gpu = true) needs cudafilters.dll (LoadPlugin it); set global QTGMC_gpu_edi = false to run NNEDI3 on the CPU")\n'
             '\treturn on\n}\n'
             'function QTGMC_gpu_use_out()\n{\n\ton = QTGMC_gpu && (VarExist("QTGMC_gpu_out") ? QTGMC_gpu_out : true)\n'
             '\tAssert(!on || FunctionExists("CudaQtgmcSharpLimit"), "QTGMC: the GPU output side (QTGMC_gpu = true) needs cudafilters.dll (LoadPlugin it); set global QTGMC_gpu_out = false to run it on the CPU")\n'
             '\treturn on\n}\n'
             '\n# Adds the frame memory of a chain (frames x the larger of the clip\'s and w x h\'s frame size) to frame_mem_need_mb and\n'
             '# raises SetMemoryMax to the total; never lowers it (AviSynth+ caps the value at the physical RAM minus 1 GB). Also\n'
             '# used by UConvertClip, so both share one total.\n'
             'function FrameMemNeed( clip c, int w, int h, float frames )\n{\n'
             '\tplanes = (c.IsY ? 1.0 : c.Is420 ? 1.5 : c.Is422 ? 2.0 : 3.0) + (c.HasAlpha ? 1 : 0)\n'
             '\tglobal frame_mem_need_mb = frame_mem_need_mb + Ceil( frames * Max( c.Width * c.Height, w * h ) * c.ComponentSize * planes / 1048576 )\n'
             '\treturn SetMemoryMax( Max( SetMemoryMax( 0 ), frame_mem_need_mb ) )\n}\n')
    text += ('\n\n# The motion analysis of QTGMC: the Cuda* filters of mvtools2 with QTGMC_gpu, else the CPU filters (same arguments).\n'
             '# With the GPU, MAnalyse always uses the wavefront search (meander=false; the CPU reference is MAnalyse with\n'
             '# meander=false, mt=false). The slice search (meander=true, the stock result) is not supported for QTGMC: the old\n'
             '# switch QTGMC_gpu_meander = true stops with an error.\n'
             'function QTGMC_gpu_wave_only()\n{\n'
             '\tAssert(!VarExist("QTGMC_gpu_meander") || !QTGMC_gpu_meander, \\\n'
             '\t       "QTGMC: QTGMC_gpu_meander = true (slice search) is not supported any more; the GPU always uses meander=false")\n'
             '\treturn false\n}\n'
             '# global QTGMC_cpu_wave = true (not declared here, default false): the CPU MAnalyse also runs meander=false, mt=false,\n'
             '# the CPU twin of the GPU wavefront search (global QTGMC_searchp = false); for md5 checks of the GPU search. Off: stock QTGMC.\n'
             'function QTGMC_cpu_wave_on()\n{\n'
             '\treturn VarExist("QTGMC_cpu_wave") ? QTGMC_cpu_wave : false\n}\n'
             + wrapper('MSuper', ['c'], sup_p)
             + nvof_wrapper(ana_p)
             + wrapper('MRecalculate', ['c', 'vectors'], rec_p))
    text += ('\n\n# GPU version of the search clip pre-filter (QTGMC "Motion Analysis" from bobbed to srchClip), equal to the CPU lines it\n'
             '# replaces; where those leave chroma undefined (masktools U=V=1, RemoveGrain -1 without ChromaMotion) the GPU copies it\n'
             '# (the luma-only analysis does not read it). download=false: token frames (only the Cuda* filters may consume them).\n'
             '# srchY (QTGMC\'s srchY: no ChromaMotion, YUV input): the chain runs on the luma of the bob only and the result gets\n'
             '# the bob chroma back before MSuper, as the CPU lines (sh_ConvertToY ... sh_CombineLC); the merges are Merge there\n'
             'function QTGMC_gpu_srchclip( clip c, int TR0, int Rep0, int SrchClipPP, bool ChromaMotion, bool RepChroma, int w, int h, \\\n'
             '                             float epsilon, bool download, bool srchY )\n'
             '{\n'
             '\tCMts  = ChromaMotion ? 255 : 0\n'
             '\tCMrg  = ChromaMotion ? 12  : -1\n'
             '\tCMgpu = ChromaMotion ? 3   : 2\n'
             '\tMall  = ChromaMotion || srchY\n'
             '\tb   = c.CudaBob( 0, 0.5 )\n'
             '\tb   = GetParity(c) ? b.AssumeTFF() : b.AssumeBFF()  # sh_Bob\n'
             '\tsb0 = srchY ? b.CudaExtractY() : b  # sbob\n'
             '\tts1 = TR0 == 1 ? sb0.CudaTemporalSoften( 1, 255, CMts, 28, 2 ) : NOP()\n'
             '\t# TR0 2: TemporalSoften 1 and 2 and the two merges in one step\n'
             '\tbin = TR0 == 0 ? sb0 : TR0 == 1 ? (Mall ? ts1.CudaMerge( sb0, 0.25 ) : ts1.CudaMergeLuma( sb0, 0.25 )) : \\\n'
             '\t                                  sb0.CudaQtgmcBinomial0( 255, CMts, 28, chroma=ChromaMotion )\n'
             '\tr0  = Rep0 == 0 ? bin : CudaKeepOnlyBobShimmerFixes( bin, sb0, Rep0, RepChroma && ChromaMotion )\n'
             '\tsb  = SrchClipPP == 1 ? r0.CudaBilinearResize( w/2, h/2 ).CudaRemoveGrain( 12, CMrg ).CudaBilinearResize( w, h ) : \\\n'
             '\t      SrchClipPP >= 2 ? r0.CudaRemoveGrain( 12, CMrg ).CudaGaussResize( w,h, 0,0, w+epsilon,h+epsilon, p=2 ) : NOP()\n'
             '\tsb  = SrchClipPP >= 2 ? (Mall ? sb.CudaMerge( r0, 0.1 ) : sb.CudaMergeLuma( r0, 0.1 )) : sb\n'
             '\ttw  = SrchClipPP == 3 ? CudaLutxy( r0, sb0, "x 3 scalef + y < x 3 scalef + x 3 scalef - y > x 3 scalef - y ? ?", use_expr=2, U=CMgpu,V=CMgpu ) : NOP()\n'
             '\ts   = SrchClipPP == 0 ? r0 : SrchClipPP < 3 ? sb : \\\n'
             '\t      CudaLutxy( sb, tw, "x 7 scalef + y < x 2 scalef + x 7 scalef - y > x 2 scalef - x 51 * y 49 * + 100 / ? ?", use_expr=2, U=CMgpu,V=CMgpu )\n'
             '\ts   = srchY ? CudaCombinePlanes( s, b, planes="YUV", source_planes="YUV", sample_clip=b ) : s\n'
             '\treturn download ? s.CudaDownload() : s\n'
             '}\n'
             '\n# NNEDI3 for QTGMC: the GPU port (its frames downloaded for the CPU filters that follow) or the plugin\n'
             'function QTGMC_gpu_nnedi3( clip c, int "field", int "nsize", int "nns", int "qual", int "pscrn", int "threads", bool "Y", bool "U", bool "V" )\n'
             '{\n'
             '\tg = QTGMC_gpu_use_edi() ? c.CudaNNEDI3( field=field, nsize=nsize, nns=nns, qual=qual, pscrn=pscrn, threads=threads, Y=Y, U=U, V=V ) : NOP()\n'
             '\treturn !QTGMC_gpu_use_edi() ? c.NNEDI3( field=field, nsize=nsize, nns=nns, qual=qual, pscrn=pscrn, threads=threads, Y=Y, U=U, V=V ) : \\\n'
             '\t       QTGMC_gpu_edi_token ? g : g.CudaDownload()\n'
             '}\n'
             '\n# The output side of QTGMC on the GPU, on the device frames of edi, from "Get the max/min value" to addNoise2 (lossed2 =\n'
             '# sharpLimit2 = repair2 for the structures QTGMC_gpuOut admits); equal to the CPU lines it replaces\n'
             'function QTGMC_gpu_outside( clip edi, clip bVec1, clip fVec1, val bVec2, val fVec2, val bVec3, val fVec3, int SubPel, int SubPelInterp, \\\n'
             '                            int hpad, int vpad, int ThSCD1, int ThSCD2, int ThSAD1, int ThSAD2, int TR1, int TR2, int SMode, bool Precise, \\\n'
             '                            int SLMode, int SLRad, int Sbb, string resharpExpr, int rgBlur, int Sovs, int Rep2, bool RepChroma, val finalNoise, \\\n'
             '                            string grainExpr, string noiseExpr, float GrainRestore, float NoiseRestore, int CNmt1, int CNmt2, \\\n'
             '                            float bbWidth, float bbHeight )\n'
             '{\n'
             '\tedi      = edi.CudaUpload()  # an interpolation made on the CPU goes to the device here; token frames pass through\n'
             '\tediSuper = edi.CudaMSuper( pel=SubPel, sharp=SubPelInterp, levels=1, hpad=hpad, vpad=vpad )\n'
             '\ttsl      = SLMode == 2       # temporal limit right after the resharp (SLMode 4 is not admitted)\n'
             '\tbComp1   = tsl ? edi.CudaMCompensate( ediSuper, bVec1, thSCD1=ThSCD1, thSCD2=ThSCD2 ) : edi\n'
             '\tfComp1   = tsl ? edi.CudaMCompensate( ediSuper, fVec1, thSCD1=ThSCD1, thSCD2=ThSCD2 ) : edi\n'
             '\tbComp3   = tsl && SLRad > 1 ? edi.CudaMCompensate( ediSuper, bVec3, thSCD1=ThSCD1, thSCD2=ThSCD2 ) : edi\n'
             '\tfComp3   = tsl && SLRad > 1 ? edi.CudaMCompensate( ediSuper, fVec3, thSCD1=ThSCD1, thSCD2=ThSCD2 ) : edi\n'
             '\tnref     = !tsl ? 0 : SLRad > 1 ? 5 : 3\n'
             '\tdegrain1 = TR1 > 0 ? edi.CudaMDegrain1( ediSuper, bVec1, fVec1, thSAD=ThSAD1, thSCD1=ThSCD1, thSCD2=ThSCD2 ) : edi\n'
             '\tdegrain2 = TR1 > 1 ? edi.CudaMDegrain1( ediSuper, bVec2, fVec2, thSAD=ThSAD1, thSCD1=ThSCD1, thSCD2=ThSCD2 ) : edi\n'
             '\tsbb1     = Sbb == 1 || Sbb == 3\n'
             '\t# binomial1, vresharp, resharp and (without a back blend before it) the temporal limit in one step\n'
             '\tresharp  = CudaQtgmcSharpLimit( edi, degrain1, fComp1, bComp1, resharpExpr, rgBlur, Sovs, degrain2=degrain2, fComp3=fComp3, \\\n'
             '\t                                bComp3=bComp3, tr1=TR1, smode=SMode, precise=Precise, nref=sbb1 ? 0 : nref )\n'
             '\tlossed1  = Sbb > 0 ? CudaQtgmcSharpLimit( edi, degrain1, edi, edi, resharpExpr, rgBlur, 0, degrain2=degrain2, tr1=TR1, smode=0, nref=0 ) : NOP()\n'
             '\t# back blend before the limit (Sbb 1, 3), with the limit fused; back blend after it (Sbb 2, 3)\n'
             '\tsharpLimit1 = sbb1 ? CudaQtgmcBackBlend( resharp, lossed1, bbWidth, bbHeight, edi=edi, fComp1=fComp1, bComp1=bComp1, fComp3=fComp3, \\\n'
             '\t                                         bComp3=bComp3, nref=nref, sovs=Sovs ) : resharp\n'
             '\tbackBlend2  = Sbb >= 2 ? CudaQtgmcBackBlend( sharpLimit1, lossed1, bbWidth, bbHeight ) : sharpLimit1\n'
             '\taddNoise1   = GrainRestore > 0.0 ? CudaQtgmcAddNoise( backBlend2, finalNoise, grainExpr, use_expr=2, lutUV=CNmt1, addUV=CNmt2 ) : backBlend2\n'
             '\tstableSuper = TR2 > 0 ? addNoise1.CudaMSuper( pel=SubPel, sharp=SubPelInterp, levels=1, hpad=hpad, vpad=vpad ) : NOP()\n'
             '\tstable      = TR2 == 0 ? addNoise1 : \\\n'
             '\t              TR2 == 1 ? addNoise1.CudaMDegrain1( stableSuper, bVec1, fVec1, thSAD=ThSAD2, thSCD1=ThSCD1, thSCD2=ThSCD2 ) : \\\n'
             '\t              TR2 == 2 ? addNoise1.CudaMDegrain2( stableSuper, bVec1, fVec1, bVec2, fVec2, thSAD=ThSAD2, thSCD1=ThSCD1, thSCD2=ThSCD2 ) : \\\n'
             '\t                         addNoise1.CudaMDegrain3( stableSuper, bVec1, fVec1, bVec2, fVec2, bVec3, fVec3, thSAD=ThSAD2, thSCD1=ThSCD1, thSCD2=ThSCD2 )\n'
             '\trepair2     = (Rep2 == 0) ? stable : CudaKeepOnlyBobShimmerFixes( stable, edi, Rep2, RepChroma )\n'
             '\treturn NoiseRestore > 0.0 ? CudaQtgmcAddNoise( repair2, finalNoise, noiseExpr, use_expr=3, clamp_float=true, lutUV=CNmt1, addUV=CNmt2 ) : repair2\n'
             '}\n')
    if crlf:
        text = text.replace('\n', '\r\n')
    open(dst, 'wb').write(text.encode('latin-1'))
    print('wrote', dst)
    for k, v in n.items():
        print('  %-12s %d replacements' % (k, v))
    return 0


if __name__ == '__main__':
    sys.exit(main())
