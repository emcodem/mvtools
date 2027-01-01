# UConvert - one AviSynth+ entry point for source, deinterlacing, frame-rate conversion and scaling.
# Tests: tests\run_tests.py and tests\run_matrix.py (their media sit outside the repo, see tests\ucdata.py).
# Chain decisions: deinterlace by input scan, scale to the target raster, frame-rate conversion none / drop / repeat / mc.
#
#   UConvert(file, out_h, out_w, out_interlace, out_rate_nom, out_rate_den, ...)
#   UConvertClip(clip, out_h, out_w, out_interlace, out_rate_nom, out_rate_den, ...)   (same, for an opened clip)
#
# out_interlace: "tff" | "bff"; not specified (or "") = progressive. out_rate_*: frame rate, never field rate.
# The output always has exactly the requested size, scan and frame rate. Colour is never touched: the output
# has the input's pixel format and colour properties. Audio is passed through as PCM (trimmed/padded to the
# video length; resampled to 48 kHz only when merged streams have different sample rates).
#
# gpu=true (default): deinterlacing (QTGMC with its GPU switches), frame-rate conversion (CudaSplatFps) and the
# interlace step (CudaConvolution) run on an NVIDIA GPU. Without a usable GPU UConvert stops with an error; gpu=false
# runs the CPU chain (QTGMC, MVTools MBlockFps, mt_convolution). Inside the GPU chain, single stages that have no GPU
# path for a format (e.g. greyscale or alpha in QTGMC) run on the CPU with the same result (cuda_cpu_fallback).
# A GPU call sets global cuda_cpu_fallback = true for the rest of the script: AviSynth+ creates further instances of
# the filters at a later Prefetch and they must decide the same way. The QTGMC switches (QTGMC_gpu ...) are restored.
#
# Required plugins: MxfSource, LSMASHSource, ffms2, SrcBuffer, MVTools fork slang-port (mvtools2 + mvtools_gpu + mvtools_nvhw + avstp, cudafilters,
# splatfps; one build, one folder), CudaConvolution 0.10+, masktools2, RgTools, plugins_JPSDR, NNEDI3CL, avsresize,
# QTGMC_gpu.avsi + Zs_RF_Shared.avsi. In the redistributable folder (build_dist.py) they sit in dlls\ next to this
# file and are loaded from there; otherwise the caller loads them (load_plugins.avs).

global uc_dir = ScriptDir()
Exist(uc_dir + "dlls\uc_load.avs") ? Import(uc_dir + "dlls\uc_load.avs") : NOP()

# Vertical low-pass kernel of the interlace step: CudaConvolution's built-in "balanced" preset, factor 1 (9 taps,
# integers / uc_interlace_divisor). Set uc_interlace_kernel to "" after the Import to take the fields without
# filtering. The GPU path runs CudaConvolution with uc_interlace_preset ("" = its built-in balanced preset); for
# other taps give a preset file with the same taps in uc_interlace_preset and the taps in uc_interlace_preset_kernel.
global uc_interlace_kernel = "43 -195 -765 4211 9796 4211 -765 -195 43"
global uc_interlace_divisor = 16384
global uc_interlace_preset = ""
global uc_interlace_preset_kernel = "43 -195 -765 4211 9796 4211 -765 -195 43"   # the factor-1 taps of uc_interlace_preset

# GPU QTGMC motion vectors from the NVIDIA optical flow accelerator (faster, not identical to the CPU search).
# false: QTGMC's own GPU search, by default the tile search CudaMAnalyseP (fast, no CPU twin, not identical to the CPU
# search); with global QTGMC_searchp = false the classic search CudaMAnalyse in fixed slices, identical to CPU QTGMC
# with global QTGMC_cpu_twin = true run with MVTOOLS_GPU_FORCE_FALLBACK=1.
global uc_qtgmc_nvof = false

# GPU frame-rate conversion: CudaSplatFps candidates from the NVIDIA optical flow accelerator (CudaNVOFAnalyse via
# MSplatVectors) instead of its built-in phase correlation. Without NVOFA (older than Turing) the built-in one is used.
global uc_frc_nvof = false

# The same two with motion vectors from NVIDIA's video encoder (CudaNVENCAnalyse of nvencmv.dll, NVENC motion
# estimation, Pascal or newer). Research option. Where both are set, the optical flow accelerator wins; without
# nvencmv.dll or NVENC the built-in search is used.
global uc_qtgmc_nvenc = false
global uc_frc_nvenc = false

# Folder for the source index files (ffms2 .ffindex; one per source file, named after its full path,
# reused while the file is unchanged). "" = the OS temp folder. The cachedir argument of a call overrides it.
# Index files belong on a local disk, not on a network share.
global uc_index_dir = ""

# QTGMC preset of the deinterlacer (both chains). "Super Fast" is about 1.5x faster on the GPU chain, at lower quality.
# "Very Slow" and "Placebo" also need FFT3DFilter or neo_fft3d (+ FFTW), which UConvert's plugin set does not load.
global uc_qtgmc_preset = "Fast"

# Kernels of the scale step: an AviSynth+ core resizer, optionally followed by its own arguments after a comma
# (e.g. "SinPowerResize, p=3.0"). "down" applies to an axis whose source window is larger than the scaled picture,
# "up" to every other axis; when the two axes need different kernels they are resized one after the other. The GPU
# chain runs the Cuda version of the same resizer (cudafilters.dll, bit-identical with the CPU filter).
global uc_scale_up = "Spline36Resize"
global uc_scale_down_h = "Spline36Resize"
global uc_scale_down_v = "Spline36Resize"
# vertical downscaling for interlaced output (the interlace step's vertical low-pass filter follows it)
global uc_scale_down_v_interlaced = "Spline36Resize"

# Soft edge between the picture and the black bars: the r of AddBorders (AviSynth+ 3.7.4 or newer; older versions keep the
# hard edge). 0: hard edge. 1: a short blur over the last pixels of picture and bar, so that a later scaler (player, TV)
# makes no bright or dark line along the bar.
global uc_border_soft = 1

# GPU chain, pictures at the output's field rate (progressive input, or interlaced input after deinterlacing),
# interlaced output (e.g. UHD 50p -> 1080i25): CudaConvolution scales and interlaces in ONE step with uc_cc_preset
# (balanced_halfup.json: the balanced preset of CudaConvolution with round_half_up; factor 2 per axis = the measured
# UHD -> HD filter, other integer factors 1..8 designed). Used where eligible (no frame-rate conversion, no crop or
# borders, 4:2:2 / 4:4:4 / planar RGB, no alpha, 8 / 10 / 12 / 16 bit, the default interlace filter: uc_interlace_kernel
# and uc_interlace_preset unchanged); everything else runs the separate scale and interlace steps. false: always the
# separate steps.
global uc_cc_onestep = true
global uc_cc_preset = uc_dir + "balanced_halfup.json"

# default of the gpu parameter (set to false after the Import to run every UConvert call on the CPU chain)
global uc_gpu_default = true

# frames in flight on the GPU chain when threads is not given. One picture's motion search fills only a small part of
# a large GPU, so several pictures must run at once (RTX 5090, 1080i25 -> 1080p50: 3 -> 147 fps, 6 -> 270, 10 -> 353;
# whole chain 75 -> 131 fps). The deinterlaced output does not depend on it. Costs about 60 MB RAM per thread.
global uc_gpu_threads = 10

# UConvert uses this pool for every plan: SrcBuffer behind the source makes the source read its file in order, whatever
# the pool asks for (RTX 4060 Ti, median fps, before -> with it: HD 50p -> 25i 114 -> 163, UHD 50p -> 25i 46 -> 51,
# UHD 50p -> 29.97i 42 -> 50; RTX 5090, 1080i25 -> 1080p50 from MKV 741 -> 1563).


function UConvert(string file, int out_h, int out_w, string "out_interlace", int "out_rate_nom", int "out_rate_den",
\                 string "source", string "cachedir", string "scan_in", int "sar_num", int "sar_den",
\                 int "out_sar_num", int "out_sar_den", string "aspect_mode", int "threads", bool "gpu")
{
    threads = Default(threads, -1)
    c = uc_Source(file, source, cachedir)
    # every source is read in order and its frames are kept: no seeks, no wrong frames (ffms2 on MPEG-2 TS/PS after a
    # seek), the same threads for every source. No Prefetch between the source and SrcBuffer.
    c = c.SrcBuffer()
    c = threads != 0 ? c.Prefetch(1) : c
    threads = threads < 0 && Default(gpu, uc_gpu_default) ? uc_gpu_threads : threads
    return UConvertClip(c, out_h, out_w, out_interlace, out_rate_nom, out_rate_den, scan_in=scan_in,
    \                   sar_num=sar_num, sar_den=sar_den, out_sar_num=out_sar_num, out_sar_den=out_sar_den,
    \                   aspect_mode=aspect_mode, threads=threads, gpu=gpu)
}


# threads < 0: automatic for a clip whose source may have no buffer (GPU chain: uc_gpu_threads with deinterlacing, else
# 1 with frame-rate conversion / 0; CPU chain 3). A pool of 10 on a source without buffer makes it seek all the time: open
# the source with SrcBuffer() directly behind it and Prefetch(1) after that, then threads=uc_gpu_threads is the fastest
# choice for every plan (what UConvert does). threads = 0: no thread pool.
# threads > 0: UConvertClip places the thread pool itself - interlaced output: Prefetch(threads) on the progressive
# chain before the interlace step and Prefetch(3) at the end; progressive output: one Prefetch(threads) at the end,
# no second pool (a Prefetch behind the pool of the deinterlacer made some runs compute every frame twice or four
# times, decided at start-up: HD 1080i -> 1080p 392 or 181 or 100 fps). Do not add a large Prefetch after it: with
# the pool behind the interlace step, threads compute the same deint/FRC frames twice (measured: 25i output at half
# speed).
# GPU frame-rate conversion: CudaSplatFps takes one frame at a time and wants its frames in order, so the pool sits
# in front of it instead, with Prefetch(1) after it and at the end (each stage in its own thread).
function UConvertClip(clip c, int out_h, int out_w, string "out_interlace", int "out_rate_nom", int "out_rate_den",
\                     string "scan_in", int "sar_num", int "sar_den", int "out_sar_num", int "out_sar_den",
\                     string "aspect_mode", int "threads", bool "gpu")
{
    threads = Default(threads, 0)
    gpu = Default(gpu, uc_gpu_default)
    threads_auto = threads < 0
    Assert(Defined(out_rate_nom) && Defined(out_rate_den) && out_rate_nom > 0 && out_rate_den > 0,
    \      "UConvert: out_rate_nom and out_rate_den are required")
    oi = LCase(Default(out_interlace, ""))
    Assert(oi == "" || oi == "tff" || oi == "bff", "UConvert: out_interlace must be 'tff', 'bff' or not specified")
    aspect_mode = LCase(Default(aspect_mode, "pillar"))
    Assert(aspect_mode == "pillar" || aspect_mode == "crop" || aspect_mode == "stretch",
    \      "UConvert: aspect_mode must be 'pillar', 'crop' or 'stretch'")

    # ---- display window (MxfSource: MxfDisplayLeft/Top/Width/Height, set only when the MXF picture descriptor's
    # display rectangle is smaller than the frame, e.g. the 32 VBI lines of D-10 720x608): cropped to it, so the
    # SAR applies to the picture alone. Not when the output has the full frame's size (D-10 -> D-10 stays intact).
    # The window is rounded inward to the chroma subsampling and, for interlaced input, to whole line pairs (4:2:0:
    # line quadruples, its chroma lines alternate between the fields too), so the crop keeps the field order.
    scan = Defined(scan_in) ? LCase(scan_in) : uc_ScanOf(c)
    Assert(scan == "p" || scan == "tff" || scan == "bff", "UConvert: scan_in must be 'p', 'tff' or 'bff'")
    win = propGetType(c, "MxfDisplayHeight") == 1 && !(c.Width == out_w && c.Height == out_h)
    wl = win ? propGetInt(c, "MxfDisplayLeft") : 0
    wt = win ? propGetInt(c, "MxfDisplayTop") : 0
    ww = win ? propGetInt(c, "MxfDisplayWidth") : c.Width
    wh = win ? propGetInt(c, "MxfDisplayHeight") : c.Height
    win = win && wl >= 0 && wt >= 0 && ww > 0 && wh > 0 && wl + ww <= c.Width && wt + wh <= c.Height
    gh = c.IsYV411 ? 4 : c.Is420 || c.Is422 || c.IsYUY2 ? 2 : 1
    gv = (scan == "p" ? 1 : 2) * (c.Is420 ? 2 : 1)
    wr = win ? (wl + ww) / gh * gh : 0
    wb = win ? (wt + wh) / gv * gv : 0
    wl = win ? (wl + gh - 1) / gh * gh : wl
    wt = win ? (wt + gv - 1) / gv * gv : wt
    ww = win ? wr - wl : ww
    wh = win ? wb - wt : wh
    win = win && ww > 0 && wh > 0
    crop_plan = win ? " | crop=" + string(ww) + "x" + string(wh) + "+" + string(wl) + "+" + string(wt) : ""
    c = win ? c.Crop(wl, wt, ww, wh) : c

    # ---- probe (caller overrides win); a missing or invalid input SAR counts as square pixels
    src = c
    sar_n = Defined(sar_num) ? sar_num : uc_PropInt(c, "_SARNum", 1)
    sar_d = Defined(sar_den) ? sar_den : uc_PropInt(c, "_SARDen", 1)
    sar_ok = sar_n > 0 && sar_d > 0
    sar_n = sar_ok ? sar_n : 1
    sar_d = sar_ok ? sar_d : 1
    same_raster = c.Width == out_w && c.Height == out_h
    osar_n = Defined(out_sar_num) ? out_sar_num : same_raster ? sar_n : 1
    osar_d = Defined(out_sar_den) ? out_sar_den : same_raster ? sar_d : 1
    Assert(osar_n > 0 && osar_d > 0, "UConvert: out_sar_num and out_sar_den must be greater than 0")
    plan = "in=" + string(c.Width) + "x" + string(c.Height) + " " + scan + " " + string(c.FrameRateNumerator) + "/" +
    \      string(c.FrameRateDenominator) + " " + c.PixelType + " sar " + string(sar_n) + ":" + string(sar_d) + crop_plan

    # ---- work format: lossless detour for formats the stage plugins cannot take, no audio, no colour props
    orig_pt = c.PixelType
    was_rgb = c.IsRGB
    full = uc_PropInt(c, "_ColorRange", was_rgb ? 0 : 1) == 0   # no property: RGB full range, YUV limited
    c = uc_ToWork(c.KillAudio())
    c = c.propDelete("_Matrix").propDelete("_Primaries").propDelete("_Transfer").propDelete("_ColorRange")
    bits = c.BitsPerComponent

    # ---- spatial plan: scaled picture size (sc_*), source window (s_*), borders (pad_*)
    sub_w = orig_pt == "YV411" ? 4 : c.Is420 || c.Is422 ? 2 : 1
    sub_h = c.Is420 ? 2 : 1
    mod_w = sub_w
    mod_h = oi == "" ? sub_h : 2 * sub_h
    Assert(out_w % mod_w == 0 && out_h % mod_h == 0, "UConvert: output size " + string(out_w) + "x" +
    \      string(out_h) + " must be a multiple of " + string(mod_w) + "x" + string(mod_h) + " for " + orig_pt +
    \      (oi == "" ? "" : " interlaced"))
    in_dar = float(c.Width) * sar_n / (float(c.Height) * sar_d)
    out_par = float(osar_n) / osar_d
    out_dar = float(out_w) * out_par / out_h
    wide = in_dar > out_dar     # the input picture is wider than the output frame
    narrow = in_dar < out_dar
    sc_w = aspect_mode == "pillar" && narrow ? Min(out_w, uc_RoundMod(out_h * in_dar / out_par, mod_w)) : out_w
    sc_h = aspect_mode == "pillar" && wide ? Min(out_h, uc_RoundMod(out_w * out_par / in_dar, mod_h)) : out_h
    s_w = aspect_mode == "crop" && wide ? c.Height * out_dar * sar_d / sar_n : float(c.Width)
    s_h = aspect_mode == "crop" && narrow ? c.Width * float(sar_n) / sar_d / out_dar : float(c.Height)
    s_left = (c.Width - s_w) / 2.0
    s_top = (c.Height - s_h) / 2.0
    pad_l = (out_w - sc_w) / 2 / mod_w * mod_w
    pad_t = (out_h - sc_h) / 2 / mod_h * mod_h
    spatial = !same_raster || sc_w != out_w || sc_h != out_h || s_w != c.Width || s_h != c.Height
    pre_scale = sc_w * sc_h < c.Width * c.Height
    scale_plan = " | scale=" + string(sc_w) + "x" + string(sc_h) + " in " + string(out_w) + "x" + string(out_h)

    # ---- temporal plan (rate decision: none, drop or repeat for integer ratios, else mc; all rates as num/den)
    i_in = scan != "p"
    i_out = oi != ""
    r_n = i_in ? 2 * c.FrameRateNumerator : c.FrameRateNumerator
    r_d = c.FrameRateDenominator
    m_n = i_out ? 2 * out_rate_nom : out_rate_nom
    m_d = out_rate_den
    r = float(r_n) / r_d
    m = float(m_n) / m_d
    half = r < 0.5 * m && !uc_IsInt(m / r)
    p_n = m_n
    p_d = half ? 2 * m_d : m_d
    p = float(p_n) / p_d
    frc = uc_Same(r, p) ? "none" : r > p && uc_IsInt(r / p) ? "drop" : p > r && uc_IsInt(p / r) ? "repeat" : "mc"
    passthrough = !spatial && uc_Same(float(c.FrameRateNumerator) / c.FrameRateDenominator,
    \             float(out_rate_nom) / out_rate_den) && scan == (i_out ? oi : "p")
    threads = threads_auto ? (gpu ? (i_in ? uc_gpu_threads : frc == "mc" ? 1 : 0) : 3) : threads
    wbits = bits == 32 ? 16 : bits   # bit depth for deinterlacing and MC frame-rate conversion
    uc_MemNeed(c, out_w, out_h, threads, gpu && i_in)

    # ---- execute
    gpu = gpu && !passthrough && (i_in || frc == "mc" || (i_out && uc_interlace_kernel != ""))
    if (gpu) {
        uc_GpuCheck()
        global cuda_cpu_fallback = true   # GPU present: only stages without a GPU path for the format use the CPU
    }
    mc_gpu = gpu && frc == "mc"
    # one-step scale + interlace: only with the default interlace filter (uc_cc_preset holds the balanced taps; a
    # changed uc_interlace_kernel / uc_interlace_preset runs the separate steps) and the bit depths CudaConvolution takes
    onestep = gpu && uc_cc_onestep && i_out && frc == "none" && !half && spatial && sc_w == out_w && sc_h == out_h &&
    \         s_w == c.Width && s_h == c.Height && !c.HasAlpha && !c.IsY && !c.Is420 &&
    \         (bits == 8 || bits == 10 || bits == 12 || bits == 16) &&
    \         uc_interlace_kernel != "" && uc_interlace_preset == "" && uc_interlace_kernel == uc_interlace_preset_kernel &&
    \         c.Width % out_w == 0 && c.Height % out_h == 0 && c.Width / out_w <= 8 && c.Height / out_h <= 8
    # tok: c may hold GPU token frames (GPU chain: QTGMC's output, the Cuda resizers, CudaSplatFps). Only Cuda*
    # filters, SplatAnalyse, CudaConvolution and CudaDownload read them; CudaDownload goes in front of every CPU step
    # (it passes normal frames through, so a stage that returned normal frames after all is fine too)
    tok = false
    if (!passthrough) {
        if ((i_in || frc == "mc") && wbits != bits) {
            # QTGMC reads normal frames, every GPU step after it takes GPU frames
            tok = gpu && !i_in && !c.HasAlpha && !c.IsY
            c = tok ? c.CudaConvertBits(wbits, dither=-1, fulls=full, fulld=full) : c.ConvertBits(wbits, dither=-1, fulls=full, fulld=full)
        }
        if (i_in) {
            c = uc_Deint(c, scan == "tff", gpu)
            tok = gpu && !c.HasAlpha
            plan = plan + " | deint=qtgmc" + (gpu ? "-gpu" + (uc_qtgmc_nvof && uc_NvofOk() ? "-nvof" : uc_qtgmc_nvenc && uc_NvencOk() ? "-nvenc" : "") : "") + " " + scan
        }
        if (spatial && pre_scale && !onestep) {
            c = uc_Scale(c, sc_w, sc_h, s_left, s_top, s_w, s_h, pad_l, pad_t, out_w, out_h, full, was_rgb, gpu, i_out)
            tok = gpu && (uc_GpuBorders(c) || sc_w == out_w && sc_h == out_h)
            plan = plan + scale_plan
        }
        if (frc == "mc") {
            # CudaSplatFps takes GPU frames as they are. With alpha or greyscale uc_FRCGpu starts with CPU steps
            c = tok && (c.HasAlpha || c.IsY) ? c.CudaDownload() : c
            c = mc_gpu && threads > 0 ? c.Prefetch(threads) : c
            c = uc_FRC(c, p_n, p_d, gpu)
            c = mc_gpu && threads > 0 ? c.Prefetch(1) : c
            tok = mc_gpu && !c.HasAlpha && !c.IsY
            plan = plan + " | frc=" + (gpu ? "splat" + (uc_frc_nvof && uc_NvofOk() ? "-nvof " : uc_frc_nvenc && uc_NvencOk() ? "-nvenc " : " ") : "mc ") + string(p_n) + "/" + string(p_d)
        }
        if (frc == "drop") {
            c = c.SelectEvery(round(r / p), 0).AssumeFPS(p_n, p_d)
            plan = plan + " | frc=drop 1/" + string(round(r / p))
        }
        back = c.BitsPerComponent != bits
        c = !back ? c : tok ? c.CudaConvertBits(bits, dither=-1, fulls=full, fulld=full) : c.ConvertBits(bits, dither=-1, fulls=full, fulld=full)
        if (spatial && !pre_scale && !onestep) {
            c = back && tok ? c.CudaDownload() : c      # float is scaled on the CPU
            c = uc_Scale(c, sc_w, sc_h, s_left, s_top, s_w, s_h, pad_l, pad_t, out_w, out_h, full, was_rgb, gpu, i_out)
            tok = gpu && (uc_GpuBorders(c) || sc_w == out_w && sc_h == out_h)
            plan = plan + scale_plan
        }
        # repeating after scaling: identical frames are scaled once
        if (frc == "repeat") {
            c = uc_Repeat(c, round(p / r)).AssumeFPS(p_n, p_d)
            plan = plan + " | frc=repeat x" + string(round(p / r))
        }
        if (half) {
            c = c.SelectEvery(1, 0, 0).AssumeFPS(m_n, m_d)
            plan = plan + " | pictures x2"
        }
        c = threads > 0 && !mc_gpu && i_out ? c.Prefetch(threads) : c
        if (i_out) {
            gpu_fields = uc_GpuFields(c, gpu)
            c = onestep ? uc_Order(c.CudaConvolution(width=out_w, height=out_h, preset=uc_cc_preset, field_order=oi, convert=false), oi == "tff")
            \          : uc_Interlace(c, oi == "tff", gpu)
            tok = !onestep && gpu_fields
            plan = plan + (onestep ? " | scale+interlace=cc " + oi : " | interlace=" + oi + (gpu && uc_interlace_kernel != "" ? " gpu" : ""))
        }
        c = tok ? c.CudaDownload() : c
    } else {
        plan = plan + " | passthrough"
    }

    # ---- output: original pixel format, colour properties, scan / SAR tags, audio
    c = uc_FromWork(c, orig_pt, was_rgb)
    c = uc_CopyProp(c, src, "_Matrix")
    c = uc_CopyProp(c, src, "_Primaries")
    c = uc_CopyProp(c, src, "_Transfer")
    c = uc_CopyProp(c, src, "_ColorRange")
    c = uc_CopyProp(c, src, "_ChromaLocation")
    c = i_out ? uc_Order(c, oi == "tff") : c.AssumeFrameBased()
    c = c.propSet("_FieldBased", oi == "tff" ? 2 : oi == "bff" ? 1 : 0)
    c = c.propSet("_SARNum", osar_n).propSet("_SARDen", osar_d)
    c = propGetType(src, "_uc_source") == 3 ? c.propSet("_uc_source", propGetString(src, "_uc_source")) : c
    plan = plan + " | out=" + string(out_w) + "x" + string(out_h) + " " + (i_out ? oi : "p") + " " +
    \      string(out_rate_nom) + "/" + string(out_rate_den) + " " + c.PixelType
    c = c.propSet("_uc_plan", plan)
    c = src.HasAudio ? AudioDub(c, src).Trim(0, 0) : c
    return threads > 0 ? c.Prefetch(mc_gpu ? 1 : i_out ? 3 : threads) : c
}


# ---------------------------------------------------------------------------------------------------------------
# 1. Source stage: MXF -> MxfSource, MOV/MP4 -> L-SMASH (no index), everything else and wherever MxfSource or
#    L-SMASH fail -> ffms2 (one index file per source, video and all audio streams).
#    Records what was used in the frame property _uc_source.

function uc_Source(string file, string "source", string "cachedir")
{
    source = LCase(Default(source, "auto"))
    Assert(source == "auto" || source == "mxf" || source == "lsmash" || source == "ffms2",
    \      "UConvert: source must be 'auto', 'mxf', 'lsmash' or 'ffms2'")
    ext = LCase(uc_Ext(file))
    kind = source != "auto" ? source : ext == "mxf" ? "mxf" : ext == "mov" || ext == "mp4" || ext == "m4v" ? "lsmash" : "ffms2"
    dir = uc_IndexDir(cachedir)
    ff = dir != "" ? uc_CacheFile(file, dir) : ""
    info = ""

    if (kind == "mxf") {
        ok = true
        try {
            c = MxfSource(file, use_audio="always")
            info = "video=mxfsource audio=" + (c.HasAudio ? "mxfsource" : "none")
        } catch (e1) {
            ok = false
        }
        if (!ok) {
            ok = true
            try {
                c = MxfSource(file, use_audio="never")
            } catch (e2) {
                ok = false
            }
            if (ok) {
                a = uc_FFAudio(file, ff)
                c = IsClip(a) ? AudioDub(c, a) : c
                info = "video=mxfsource audio=" + (IsClip(a) ? "ffms2" : "none") + " (MxfSource audio: " + e1 + ")"
            } else {
                kind = "ffms2"
                info = " (MxfSource: " + e2 + ")"
            }
        }
    }
    if (kind == "lsmash") {
        ok = true
        try {
            c = LSMASHVideoSource(file)
        } catch (e3) {
            ok = false
        }
        if (ok) {
            # no audio track L-SMASH can open (e.g. big-endian PCM in some cameras' MP4): the audio from ffms2
            a = uc_LSAudio(file)
            la = IsClip(a)
            a = la ? a : uc_FFAudio(file, ff)
            c = IsClip(a) ? AudioDub(c, a) : c
            info = "video=lsmash audio=" + (la ? "lsmash" : IsClip(a) ? "ffms2 (none from L-SMASH)" : "none")
        } else {
            kind = "ffms2"
            info = " (L-SMASH: " + e3 + ")"
        }
    }
    if (kind == "ffms2") {
        uc_FFIndex(file, ff)
        c = ff != "" ? FFVideoSource(file, cachefile=ff) : FFVideoSource(file, cache=false)
        a = uc_FFAudio(file, ff)
        c = IsClip(a) ? AudioDub(c, a) : c
        info = "video=ffms2 audio=" + (IsClip(a) ? "ffms2" : "none") + info
    }
    return c.propSet("_uc_source", uc_OneLine(info))
}

# All audio tracks of a QuickTime/MP4 file via L-SMASH (track numbers start at 1).
function uc_LSAudio(string file)
{
    acc = "none"
    miss = 0
    i = 1
    while (i < 32 && miss < 4) {
        ok = true
        try {
            a = LSMASHAudioSource(file, track=i)
        } catch (e) {
            ok = false
        }
        miss = ok ? 0 : (i > 1 ? miss + 1 : 0)
        acc = ok ? (IsClip(acc) ? uc_AudioJoin(acc, a) : a) : acc
        i = i + 1
    }
    return acc
}

# Append the channels of b to a. Different sample rates: both to 48 kHz; different sample types: common
# lossless type (wider integer, or float if one is float).
function uc_AudioJoin(clip a, clip b)
{
    to48 = a.AudioRate != b.AudioRate
    a = to48 && a.AudioRate != 48000 ? a.ResampleAudio(48000) : a
    b = to48 && b.AudioRate != 48000 ? b.ResampleAudio(48000) : b
    flt = a.IsAudioFloat || b.IsAudioFloat
    same = a.IsAudioFloat == b.IsAudioFloat && a.AudioBits == b.AudioBits
    wide = Max(a.AudioBits, b.AudioBits)
    a = same ? a : flt ? a.ConvertAudioToFloat() : wide == 32 ? a.ConvertAudioTo32bit() : a.ConvertAudioTo24bit()
    b = same ? b : flt ? b.ConvertAudioToFloat() : wide == 32 ? b.ConvertAudioTo32bit() : b.ConvertAudioTo24bit()
    return MergeChannels(a, b)
}

# Folder for index files: cachedir= of the call, else uc_index_dir, else the OS temp folder (MTempDir of mvtools2).
# "" (only with an mvtools2 without MTempDir): no index file is written.
function uc_IndexDir(string "cachedir")
{
    dir = Defined(cachedir) && cachedir != "" ? cachedir : uc_index_dir
    try {
        dir = dir != "" ? dir : MTempDir()
    } catch (e) {
        dir = ""
    }
    return dir
}

# ffms2 index file in that folder, named after the full source path (never next to the source).
function uc_CacheFile(string file, string cachedir)
{
    name = ReplaceStr(ReplaceStr(ReplaceStr(ReplaceStr(file, ":", "_"), "\", "_"), "/", "_"), " ", "_")
    dir = RightStr(cachedir, 1) == "\" || RightStr(cachedir, 1) == "/" ? cachedir : cachedir + "\"
    return dir + name + ".ffindex"
}

# ffms2 index with the video and every audio track, written once to ff (one pass over the file); without ff
# nothing is written and each ffms2 call indexes the file itself. Called as a statement (returns 0).
function uc_FFIndex(string file, string ff)
{
    return ff != "" ? FFIndex(file, cachefile=ff, indexmask=-1) : 0
}

# All audio streams of a file via ffms2, merged in stream order; "none" if there is no audio. With the index file a
# probe only reads that file, so every stream is tried up to 4 non-audio streams in a row (without ff every probe
# indexes the file again). adjustdelay=-1: aligned to the first video track.
function uc_FFAudio(string file, string ff)
{
    uc_FFIndex(file, ff)
    acc = "none"
    miss = 0
    i = 0
    while (i < 32 && miss < 4) {
        a = uc_FFAudioStream(file, ff, i)
        acc = IsClip(a) ? (IsClip(acc) ? uc_AudioJoin(acc, a) : a) : acc
        miss = IsClip(a) ? 0 : miss + 1
        i = i + 1
    }
    return acc
}

function uc_FFAudioStream(string file, string ff, int i)
{
    try {
        a = ff != "" ? FFAudioSource(file, track=i, cachefile=ff, adjustdelay=-1)
        \            : FFAudioSource(file, track=i, cache=false, adjustdelay=-1)
    } catch (e) {
        a = "none"
    }
    return a
}


# ---------------------------------------------------------------------------------------------------------------
# 2. Probe helpers

# Scan type from _FieldBased (0 progressive, 1 BFF, 2 TFF) at up to five frames spread over the clip; the first
# interlaced one wins (no further frames are read). No property at all = progressive.
function uc_ScanOf(clip c)
{
    res = "p"
    k = 0
    while (res == "p" && k <= 4) {
        fb = uc_PropInt(c, "_FieldBased", 0, offset=(c.FrameCount - 1) * k / 4)
        res = fb == 2 ? "tff" : fb == 1 ? "bff" : "p"
        k = k + 1
    }
    return res
}


# ---------------------------------------------------------------------------------------------------------------
# 4. Stage functions

# Stops with the reason when the GPU stages cannot run here (no NVIDIA GPU, driver too old, ...).
function uc_GpuCheck()
{
    msg = ""
    try {
        t = BlankClip(length=2, width=64, height=64, pixel_type="YUV422P10").CudaConvolution()
        t = propGetType(t, "_FieldBased")   # renders frame 0: the GPU engine runs once
    } catch (e) {
        msg = e
    }
    Assert(msg == "", "UConvert: gpu=true needs a usable NVIDIA GPU - " + uc_OneLine(msg) + " - use gpu=false for the CPU chain")
}

# Bob deinterlace to field rate. Alpha (unsupported by QTGMC) is deinterlaced as a separate luma clip.
# gpu: QTGMC_gpu.avsi's switches (motion search, search clip, NNEDI3 and output side on the GPU). CudaNNEDI3 is exact
# against plugins_JPSDR nnedi3's AVX2 + FMA path; where it cannot be (older CPU, above 10 bit, other settings) it runs
# the plugin itself (cuda_cpu_fallback, set by UConvertClip), same result.
function uc_Deint(clip c, bool tff, bool "gpu")
{
    gpu = Default(gpu, false)
    # QTGMC's noise processing of these presets runs FFT3DFilter / neo_fft3d, which UConvert's plugin set does not load
    np = LCase(uc_qtgmc_preset) == "very slow" || LCase(uc_qtgmc_preset) == "placebo"
    Assert(!np || FunctionExists("neo_fft3d") || FunctionExists("FFT3DFilter"), "UConvert: uc_qtgmc_preset = '" +
    \      uc_qtgmc_preset + "' needs FFT3DFilter or neo_fft3d (with the FFTW library), which are not loaded; load them " +
    \      "or use a faster preset (Slower or faster)")
    # the script's QTGMC switches, restored after the calls (QTGMC reads them only while it builds its chain), so a
    # QTGMC call of the script after UConvert runs as the script set it up
    s_gpu = uc_VarOr("QTGMC_gpu", false)
    s_search = uc_VarOr("QTGMC_gpu_search", true)   # a missing part switch follows QTGMC_gpu, as true does
    s_tokens = uc_VarOr("QTGMC_gpu_tokens", true)
    s_out = uc_VarOr("QTGMC_gpu_out", true)
    s_edi = uc_VarOr("QTGMC_gpu_edi", true)
    s_nvof = uc_VarOr("QTGMC_gpu_nvof", false)
    s_nvenc = uc_VarOr("QTGMC_gpu_nvenc", false)
    s_out_tokens = uc_VarOr("QTGMC_gpu_out_tokens", false)
    # QTGMC_searchp = true (the GPU tile search) stops a CPU QTGMC with an error: off for the CPU chain
    s_sp = !gpu && VarExist("QTGMC_searchp") ? QTGMC_searchp : false
    if (s_sp) {
        global QTGMC_searchp = false
    }
    global QTGMC_gpu = gpu
    global QTGMC_gpu_search = gpu
    global QTGMC_gpu_tokens = gpu
    global QTGMC_gpu_out = gpu
    global QTGMC_gpu_edi = gpu
    global QTGMC_gpu_nvof = gpu && uc_qtgmc_nvof
    global QTGMC_gpu_nvenc = gpu && uc_qtgmc_nvenc
    # without alpha the GPU result stays on the GPU as token frames (the caller downloads before CPU steps); with
    # alpha the planes are joined on the CPU
    global QTGMC_gpu_out_tokens = gpu && !c.HasAlpha
    m = c.HasAlpha ? c.RemoveAlphaPlane() : c
    # the frame memory of the whole chain is already counted (uc_MemNeed): QTGMC must not add its own
    global QTGMC_gpu_mem_counted = true
    d = uc_Order(m, tff).QTGMC(Preset=uc_qtgmc_preset)
    d = c.HasAlpha ? d.AddAlphaPlane(uc_Order(c.ExtractA(), tff).QTGMC(Preset=uc_qtgmc_preset)) : d
    global QTGMC_gpu_mem_counted = false
    global QTGMC_gpu = s_gpu
    global QTGMC_gpu_search = s_search
    global QTGMC_gpu_tokens = s_tokens
    global QTGMC_gpu_out = s_out
    global QTGMC_gpu_edi = s_edi
    global QTGMC_gpu_nvof = s_nvof
    global QTGMC_gpu_nvenc = s_nvenc
    global QTGMC_gpu_out_tokens = s_out_tokens
    if (s_sp) {
        global QTGMC_searchp = true
    }
    return d.AssumeFrameBased()
}

# Value of the script variable name, or def where it does not exist.
function uc_VarOr(string name, val def)
{
    return VarExist(name) ? Eval(name) : def
}

# Motion-compensated frame-rate conversion (benchmarked settings; HD: pel 4 / 16x16, UHD: pel 2 / 32x32).
# Clean cut: blend=false + MVTools scene-change detection. Alpha is compensated with the picture's vectors.
function uc_FRC(clip c, int num, int den, bool "gpu")
{
    return Default(gpu, false) ? uc_FRCGpu(c, num, den) : uc_FRCCpu(c, num, den)
}

# GPU: CudaSplatFps with its default settings. Greyscale runs as 4:4:4 with neutral chroma;
# alpha is converted with the picture's motion candidates (SplatAnalyse of the picture). SplatFps refuses 4:2:0 sited
# on the luma rows (_ChromaLocation 2..5): such clips are treated as left-sited here (the output gets the source's
# property back at the end). c may hold GPU frames (not with alpha or greyscale); the result holds GPU frames, with
# alpha or greyscale normal frames (the planes are joined / extracted on the CPU).
function uc_FRCGpu(clip c, int num, int den)
{
    m = c.HasAlpha ? c.RemoveAlphaPlane() : c
    grey = m.IsY
    m = grey ? m.ConvertToYUV444() : m
    m = m.Is420 && uc_PropInt(m, "_ChromaLocation", 0) >= 2 ? m.propSet("_ChromaLocation", 0) : m
    nvof = uc_frc_nvof && uc_NvofOk()
    nvenc = !nvof && uc_frc_nvenc && uc_NvencOk()
    # NVOFA / NVENC: 4x4 blocks match SplatFps' grid; hpad / vpad 64 limit the vectors to 64 pixels per frame.
    # CudaSplatFps and MSplatVectors take frames one at a time, so each hardware call would wait for the previous one:
    # Prefetch(4) on each analysis and on the vectors keeps several calls in flight (RTX 5090 1080p59.94 -> 50 10-bit
    # 4:2:2: 96 -> 265 fps, RTX 4060 Ti 43 -> 139 fps; the vectors are the same).
    vec = nvof ? MSplatVectors(m.CudaNVOFAnalyse(isb=true, delta=1, blksize=4, overlap=0, pel=2, hpad=64, vpad=64).Prefetch(4),
    \                          m.CudaNVOFAnalyse(isb=false, delta=1, blksize=4, overlap=0, pel=2, hpad=64, vpad=64).Prefetch(4))
    \   : nvenc ? MSplatVectors(m.CudaNVENCAnalyse(isb=true, delta=1, blksize=4, overlap=0, pel=2, hpad=64, vpad=64).Prefetch(4),
    \                           m.CudaNVENCAnalyse(isb=false, delta=1, blksize=4, overlap=0, pel=2, hpad=64, vpad=64).Prefetch(4))
    \   : Undefined()
    vec = nvof || nvenc ? vec.Prefetch(4) : vec
    out = nvof || nvenc ? m.CudaSplatFps(num, den, vectors=vec) : m.CudaSplatFps(num, den)
    out = c.HasAlpha || grey ? out.CudaDownload() : out
    if (c.HasAlpha) {
        ac = c.ExtractA().ConvertToYUV444()
        vec = nvof || nvenc ? vec : m.SplatAnalyse()
        av = ac.CudaSplatFps(num, den, vectors=vec).CudaDownload().ExtractY()
    }
    out = grey ? out.ExtractY() : out
    return c.HasAlpha ? out.AddAlphaPlane(av) : out
}

# true when the NVIDIA optical flow accelerator can be used (cudafilters loaded, mvtools_nvhw.dll present, an NVIDIA GPU with NVOFA)
function uc_NvofOk()
{
    return FunctionExists("CudaNVOFAvailable") ? CudaNVOFAvailable() : false
}

# true when NVENC motion estimation can be used (nvencmv loaded, a GPU with NVENC ME-only mode, Pascal or newer)
function uc_NvencOk()
{
    return FunctionExists("CudaNVENCAvailable") ? CudaNVENCAvailable() : false
}

function uc_FRCCpu(clip c, int num, int den)
{
    m = c.HasAlpha ? c.RemoveAlphaPlane() : c
    big = m.Width * m.Height > 2500000
    pel = big ? 2 : 4
    bs = big ? 32 : 16
    sup = MSuper(m, pel=pel, hpad=16, vpad=16, rfilter=4)
    bv = MAnalyse(sup, isb=true, blksize=bs, overlap=bs / 2, search=3, searchparam=2, truemotion=true, chroma=false)
    fv = MAnalyse(sup, isb=false, blksize=bs, overlap=bs / 2, search=3, searchparam=2, truemotion=true, chroma=false)
    out = MBlockFps(m, sup, bv, fv, num=num, den=den, mode=3, blend=false)
    if (c.HasAlpha) {
        ac = CombinePlanes(c.ExtractA(), m, m, planes="YUV", source_planes="YUV", pixel_type=m.PixelType)
        asup = MSuper(ac, pel=pel, hpad=16, vpad=16, rfilter=4)
        out = out.AddAlphaPlane(MBlockFps(ac, asup, bv, fv, num=num, den=den, mode=3, blend=false).ExtractY())
    }
    return out
}

# Resize the source window to w x h (kernels uc_scale_*), then pad to out_w x out_h with black. Resize only: no
# matrix, range or subsampling change. gpu: the Cuda resizers (they take normal and token frames and return token
# frames; formats without a GPU path run the CPU resizer, cuda_cpu_fallback); the borders too (uc_GpuBorders).
function uc_Scale(clip c, int w, int h, float s_left, float s_top, float s_w, float s_h, int pad_l, int pad_t,
\                 int out_w, int out_h, bool full, bool rgb, bool "gpu", bool "i_out")
{
    gpu = Default(gpu, false)
    kh = w < s_w ? uc_scale_down_h : uc_scale_up
    kv = h < s_h ? (Default(i_out, false) ? uc_scale_down_v_interlaced : uc_scale_down_v) : uc_scale_up
    pre = gpu ? "Cuda" : ""
    c = kh == kv ? uc_Resize(c, pre, kh, w, h, s_left, s_top, s_w, s_h)
    \   : uc_Resize(uc_Resize(c, pre, kh, w, c.Height, s_left, 0.0, s_w, float(c.Height)), pre, kv, w, h, 0.0, s_top, float(w), s_h)
    black = rgb ? (full ? $000000 : $101010) : full ? $008080 : $108080
    if (w == out_w && h == out_h) {
        return c
    }
    pre = gpu && uc_GpuBorders(c) ? "Cuda" : ""
    c = gpu && pre == "" ? c.CudaDownload() : c
    soft = uc_border_soft != 0 && IsVersionOrGreater(3, 7, 4) ? ", r=uc_border_soft" : ""
    return Eval("c." + pre + "AddBorders(pad_l, pad_t, out_w - w - pad_l, out_h - h - pad_t, color_yuv=black" + soft + ")")
}

# Whether the borders of clip c are added on the GPU: not with alpha (no GPU path), and not for float, which the
# Cuda resizers scale on the CPU (an upload for the borders alone would cost more than it saves).
function uc_GpuBorders(clip c)
{
    return !c.HasAlpha && c.BitsPerComponent < 32
}

# One resizer call: pre + the resizer named in k (with the arguments after its first comma) on the source window.
function uc_Resize(clip c, string pre, string k, int w, int h, float l, float t, float sw, float sh)
{
    i = FindStr(k, ",")
    name = i > 0 ? LeftStr(k, i - 1) : k
    extra = i > 0 ? MidStr(k, i) : ""
    return Eval("c." + pre + name + "(w, h, src_left=l, src_top=t, src_width=sw, src_height=sh" + extra + ")")
}

# Progressive frames at field rate -> interlaced: a vertical low-pass filter (uc_interlace_kernel) on the
# progressive picture, then each field's lines (first field from the earlier frame). 4:2:0 is filtered and woven at
# 4:2:2 and subsampled as interlaced video: the chroma of each field comes from that field's lines, at the positions
# interlaced 4:2:0 has (a quarter field line below / above the field's middle, not the middle).
# The result holds GPU frames when uc_GpuFields(c, gpu) says so.
function uc_Interlace(clip c, bool tff, bool "gpu")
{
    return uc_GpuFields(c, gpu) ? uc_InterlaceTokens(c, tff) : uc_InterlaceFrames(c, tff, gpu)
}

# Whether the interlace step of clip c stays on the GPU from end to end: the formats CudaConvolution takes, 14 bit and
# float by way of 16 bit, and 4:2:0 (not float, whose chroma step has no GPU path).
function uc_GpuFields(clip c, bool "gpu")
{
    bits = c.BitsPerComponent
    return Default(gpu, false) && uc_interlace_kernel != "" && !c.HasAlpha && !c.IsY && !(c.Is420 && bits == 32)
}

# GPU frames in and out. CudaConvolution returns woven frames.
function uc_InterlaceTokens(clip c, bool tff)
{
    pt = c.PixelType
    x = c.Is420 ? c.Cudaz_ConvertFormat(pixel_type=uc_PT422(pt), resample_filter="spline36") : c
    w = uc_Order(uc_InterlaceGpu(x, tff, true), tff)
    return c.Is420 ? uc_Order(w.Cudaz_ConvertFormat(pixel_type=pt, resample_filter="spline36", interlaced=true), tff) : w
}

# Normal frames out: the CPU chain, and the formats that need a CPU step around CudaConvolution.
function uc_InterlaceFrames(clip c, bool tff, bool "gpu")
{
    # CudaConvolution reads GPU frames of the formats it takes; every other way reads normal frames
    bits = c.BitsPerComponent
    c = Default(gpu, false) && (c.Is420 || c.IsY || bits == 14 || bits == 32 || uc_interlace_kernel == "") ? c.CudaDownload() : c
    pt = c.PixelType
    x = c.Is420 ? c.z_ConvertFormat(pixel_type=uc_PT422(pt), resample_filter="spline36") : c
    f = Default(gpu, false) && uc_interlace_kernel != "" ? uc_Order(uc_InterlaceGpu(x, tff), tff).SeparateFields()
    \                                                    : uc_FieldsCpu(x, tff)
    # the fields are woven last: with an odd number of input frames the missing last field repeats the field before
    w = uc_Order(uc_Order(f, tff).Weave(), tff)
    return c.Is420 ? uc_Order(w.z_ConvertFormat(pixel_type=pt, resample_filter="spline36", interlaced=true), tff) : w
}

# CPU: filter (mt_convolution; none with uc_interlace_kernel = ""), then the two fields of each output frame.
function uc_FieldsCpu(clip c, bool tff)
{
    x = uc_interlace_kernel == "" ? c : c.mt_convolution(horizontal="1", vertical=uc_interlace_kernel, total=uc_interlace_divisor, Y=3, U=3, V=3, A=3)
    return uc_Order(x, tff).SeparateFields().SelectEvery(4, 0, 3)
}

# GPU: CudaConvolution (preset uc_interlace_preset, "" = built-in balanced) filters and takes the fields in one step
# (same taps; 10-bit arithmetic, so 8-bit results can differ from mt_convolution by one code). Formats it does not
# take are prepared losslessly where possible: greyscale as 4:4:4, 14 bit / float via 16 bit, alpha as a separate
# greyscale clip. tokens: GPU frames from end to end (not for greyscale and alpha).
function uc_InterlaceGpu(clip c, bool tff, bool "tokens")
{
    Assert(uc_interlace_kernel == uc_interlace_preset_kernel, "UConvert: uc_interlace_kernel differs from the taps of " +
    \      (uc_interlace_preset == "" ? "the built-in balanced preset" : uc_interlace_preset) +
    \      " (uc_interlace_preset_kernel); change both, or use gpu=false")
    tokens = Default(tokens, false)
    m = c.HasAlpha ? c.RemoveAlphaPlane() : c
    bits = m.BitsPerComponent
    x = m.IsY ? m.ConvertToYUV444() : m
    x = bits != 14 && bits != 32 ? x : tokens ? x.CudaConvertBits(16) : x.ConvertBits(16)
    w = uc_interlace_preset == "" ? x.CudaConvolution(field_order=tff ? "tff" : "bff", convert=false, token_out=tokens)
    \                             : x.CudaConvolution(preset=uc_interlace_preset, field_order=tff ? "tff" : "bff", convert=false, token_out=tokens)
    w = m.IsY ? w.ExtractY() : w
    w = w.BitsPerComponent == bits ? w : tokens ? w.CudaConvertBits(bits) : w.ConvertBits(bits)
    return c.HasAlpha ? w.AddAlphaPlane(uc_InterlaceGpu(c.ExtractA(), tff)) : w
}

# Each frame n times.
function uc_Repeat(clip c, int n)
{
    sel = "0"
    for (i = 2, n) {
        sel = sel + ",0"
    }
    return Eval("c.SelectEvery(1," + sel + ")")
}


# ---------------------------------------------------------------------------------------------------------------
# Lossless format detour. Work format: planar; RGB relabelled as YUV 4:4:4 (G in Y, B in U, R in V) so QTGMC
# and MVTools take it. Values are never converted.

# AviSynth's frame cache (SetMemoryMax; default a quarter of the RAM, at most 4096 MB) must hold the frames in flight,
# else frames are freed and allocated again all the time (page faults; UHD deinterlacing 38 instead of 256 fps at 4096 MB).
# 40 frames of the largest frame size per in-flight thread: measured 28-37 at SD, HD and UHD for the whole chain
# (deinterlacing included). Each UConvertClip call adds its need (two chains in one script need both) through
# FrameMemNeed of QTGMC_gpu.avsi, one total with direct GPU QTGMC calls; a larger value set by the user stays.
# Deinterlacing on the GPU holds many frames even with few threads: with less than about 250 frames (1 thread) or 280 (4) a UHD chain makes
# its frames again and again (RTX 5090, 1 thread: 0.7 instead of 59 fps, 4 threads: 3 instead of 98).
function uc_MemNeed(clip c, int w, int h, int threads, bool deint)
{
    frames = 40.0 * Max(threads, 1)
    return FrameMemNeed(c, w, h, deint ? Max(frames, 240 + 16.0 * Max(threads, 1)) : frames)
}

function uc_ToWork(clip c)
{
    c = c.IsYUY2 ? c.ConvertToYV16() : c
    # 4:1:1 (MVTools crashes on it) -> 4:4:4 by sample duplication; uc_FromWork takes every 4th sample back
    c = c.IsYV411 ? c.ConvertToYV24(chromaresample="point") : c
    c = c.IsRGB && !c.IsPlanar ? (c.HasAlpha ? c.ConvertToPlanarRGBA() : c.ConvertToPlanarRGB()) : c
    return c.IsRGB ? CombinePlanes(c, planes=c.HasAlpha ? "YUVA" : "YUV", source_planes=c.HasAlpha ? "GBRA" : "GBR",
    \                              pixel_type=uc_PT(c.HasAlpha ? "YUVA444" : "YUV444", c.BitsPerComponent)) : c
}

function uc_FromWork(clip c, string orig_pt, bool was_rgb)
{
    c = was_rgb ? CombinePlanes(c, planes=c.HasAlpha ? "GBRA" : "GBR", source_planes=c.HasAlpha ? "YUVA" : "YUV",
    \                           pixel_type=uc_PT(c.HasAlpha ? "RGBAP" : "RGBP", c.BitsPerComponent)) : c
    return orig_pt == "YV411" ? CombinePlanes(c.ExtractY(), c.ExtractU().PointResize(c.Width / 4, c.Height),
    \                                         c.ExtractV().PointResize(c.Width / 4, c.Height), planes="YUV",
    \                                         pixel_type="YV411")
    \    : orig_pt == "YUY2" ? c.ConvertToYUY2()
    \    : orig_pt == "RGB24" ? c.ConvertToRGB24()
    \    : orig_pt == "RGB32" ? c.ConvertToRGB32()
    \    : orig_pt == "RGB48" ? c.ConvertToRGB48()
    \    : orig_pt == "RGB64" ? c.ConvertToRGB64()
    \    : c
}

# Pixel type name for a family ("YUV444", "YUVA444", "RGBP", "RGBAP") and bit depth.
function uc_PT(string family, int bits)
{
    return bits == 8 ? (family == "YUV444" ? "YV24" : family)
    \    : bits == 32 ? family + (family == "RGBP" || family == "RGBAP" ? "S" : "PS")
    \    : family + (family == "RGBP" || family == "RGBAP" ? "" : "P") + string(bits)
}

# 4:2:0 pixel type -> the matching 4:2:2 one.
function uc_PT422(string pt)
{
    return pt == "YV12" ? "YV16" : ReplaceStr(pt, "420", "422")
}


# ---------------------------------------------------------------------------------------------------------------
# Small helpers

# Integer frame property of frame `offset` (default 0), or def when the frame does not have it.
function uc_PropInt(clip c, string key, int def, int "offset")
{
    offset = Default(offset, 0)
    return propGetType(c, key, offset=offset) == 1 ? propGetInt(c, key, offset=offset) : def
}

function uc_CopyProp(clip c, clip src, string key)
{
    return propGetType(src, key) == 1 ? c.propSet(key, propGetInt(src, key)) : c.propDelete(key)
}

function uc_Order(clip c, bool tff) { return tff ? c.AssumeTFF() : c.AssumeBFF() }

function uc_Same(float a, float b) { return Abs(a - b) <= 0.000001 * Max(Abs(a), Abs(b)) }

function uc_IsInt(float x) { return x >= 1.0 && Abs(x - Round(x)) <= 0.000001 * x }

function uc_RoundMod(float x, int m) { return Max(m, Round(x / m) * m) }

function uc_Ext(string file)
{
    dot = FindStr(RevStr(file), ".")
    return dot > 0 ? RightStr(file, dot - 1) : ""
}

function uc_OneLine(string s)
{
    return ReplaceStr(ReplaceStr(s, Chr(13), " "), Chr(10), " ")
}
