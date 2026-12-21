# Loads the GPU QTGMC bundle from the folder this file is in: Import it, then call QTGMC as usual.
#
#   Import("<bundle folder>\QTGMC_gpu_load.avsi")
#   QTGMC_gpu_on()                         # = global QTGMC_gpu = true: GPU for everything that has a GPU version (default after this Import: off)
#   c.QTGMC(Preset="Fast")
#
# A GPU stage that cannot run on this machine or with these settings stops with an error naming the reason; set
# global cuda_cpu_fallback = true before QTGMC to run such stages on the CPU instead (same result, slower).
#
# All DLLs come from .\plugins (mvtools2.dll, mvtools_gpu.dll, mvtools_nvhw.dll, cudafilters.dll and avstp.dll must stay
# together and come from one build). FFT3DFilter (QTGMC Very Slow / Placebo noise processing) needs the FFTW library:
# it is loaded here with LoadDLL, so nothing has to be added to PATH.

QTGMC_gpu_bundle = ScriptDir()
QTGMC_gpu_plugins = QTGMC_gpu_bundle + "plugins\"
LoadPlugin(QTGMC_gpu_plugins + "LoadDLL.dll")
LoadDLL(QTGMC_gpu_plugins + "libfftw3f-3.dll")
LoadPlugin(QTGMC_gpu_plugins + "mvtools2.dll")
LoadPlugin(QTGMC_gpu_plugins + "cudafilters.dll")
# nvencmv.dll (CudaNVENCAnalyse, QTGMC_gpu_nvenc) is optional
Exist(QTGMC_gpu_plugins + "nvencmv.dll") ? LoadPlugin(QTGMC_gpu_plugins + "nvencmv.dll") : NOP()
LoadPlugin(QTGMC_gpu_plugins + "ffms2.dll")
LoadPlugin(QTGMC_gpu_plugins + "masktools2.dll")
LoadPlugin(QTGMC_gpu_plugins + "RgTools.dll")
LoadPlugin(QTGMC_gpu_plugins + "plugins_JPSDR.dll")
LoadPlugin(QTGMC_gpu_plugins + "fft3dfilter.dll")
LoadPlugin(QTGMC_gpu_plugins + "yadifmod2.dll")
Import(QTGMC_gpu_bundle + "scripts\mtmodes.avsi")
Import(QTGMC_gpu_bundle + "scripts\Zs_RF_Shared.avsi")
Import(QTGMC_gpu_bundle + "scripts\SMDegrain.avsi")
Import(QTGMC_gpu_bundle + "scripts\QTGMC_gpu.avsi")

# QTGMC_gpu = true: everything on the GPU (search clip, motion analysis, NNEDI3, output side). The parts only follow
# QTGMC_gpu while the script has not set their switch: global QTGMC_gpu_search / QTGMC_gpu_edi / QTGMC_gpu_out = false
# after QTGMC_gpu_on() puts that part back on the CPU (tests, comparisons). The motion search is the
# wavefront search (MAnalyse meander=false): exact against the CPU MAnalyse with meander=false, mt=false, with slightly
# different vectors than the stock CPU QTGMC (the slice search, QTGMC_gpu_meander = true, is not supported any more)
# QTGMC_gpu_nvof (global QTGMC_gpu_nvof = true after QTGMC_gpu_on()): the vectors come from the NVIDIA optical flow
# accelerator instead of a search; not exact, about as fast as the wavefront search
# QTGMC_gpu_nvenc (global QTGMC_gpu_nvenc = true after QTGMC_gpu_on()): the vectors come from the video encoder's motion
# estimation (CudaNVENCAnalyse of nvencmv.dll, also on cards without NVOFA); not exact; further arguments in
# QTGMC_gpu_nvenc_args, e.g. global QTGMC_gpu_nvenc_args = """, channels="yuv" """
# QTGMC_gpu_out_tokens (global QTGMC_gpu_out_tokens = true after QTGMC_gpu_on()): QTGMC returns token frames (device
# frames) for a chain that goes on with Cuda* filters; CudaDownload() at the end gives normal frames
function QTGMC_gpu_on()
{
	global QTGMC_gpu = true
	# QTGMC_searchp = true of the script, put aside by QTGMC_gpu_off()
	if (VarExist("QTGMC_gpu_off_searchp") && QTGMC_gpu_off_searchp) {
		global QTGMC_searchp = true
		global QTGMC_gpu_off_searchp = false
	}
	return true
}

# every GPU switch off: QTGMC is the stock CPU QTGMC. QTGMC_searchp = true (the GPU tile search) is off until
# QTGMC_gpu_on(), else the CPU QTGMC would stop with an error.
function QTGMC_gpu_off()
{
	global QTGMC_gpu = false
	global QTGMC_gpu_out_tokens = false
	if (VarExist("QTGMC_searchp") && QTGMC_searchp) {
		global QTGMC_searchp = false
		global QTGMC_gpu_off_searchp = true
	}
	return true
}
