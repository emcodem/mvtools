# Example plugin set for UConvert (FFAStrans 1.4.2 bundle + tools + MxfSource + GPU plugins). Copy it to
# load_plugins.avs (not tracked: one machine's paths), which the tests and build_dist.py read, and set the paths.
# FFAStrans jobs load the same plugins from their own bundle; adjust the paths there.
# GPU set (G): mvtools2 / mvtools_gpu / mvtools_nvhw / cudafilters / splatfps from the mvtools fork (branch slang-port,
# e.g. its release package); they must come from one build and sit in one folder. mvtools2 loads
# mvtools_gpu.dll, mvtools_nvhw.dll and avstp.dll from its own folder at run time (build_dist.py copies them along).
# QTGMC_gpu.avsi = QTGMC 3.395s mod (AVS-Stuff Community, luma-only search clip; needs its Zs_RF_Shared.avsi V1.166) patched by make_qtgmc_gpu.py; with its GPU switches off it is the stock CPU QTGMC (its CPU
# calls pass every MAnalyse argument by name: mvtools2 2.7.48 or newer, this fork or the stock one).
FF = "C:/path/to/ffastrans/Processors/avs_plugins"
T  = "C:/path/to/tools"   # folder with lsmash/x64/LSMASHSource.dll (+ lsmash/AviSynth/LICENSE)
G  = "C:/path/to/gpu_package"   # plugins/ (mvtools2, mvtools_gpu, mvtools_nvhw, cudafilters, splatfps), scripts/ (QTGMC_gpu, Zs_RF_Shared)
CC = "C:/path/to/CudaConvolution"
LoadPlugin("C:/path/to/mxfsource.dll")
LoadPlugin(T + "/lsmash/x64/LSMASHSource.dll")
LoadPlugin(FF + "/ffms2/x64/ffms2.dll")
LoadPlugin("C:/path/to/srcbuffer/srcbuffer.dll")   # github.com/emcodem/avisynth_srcbuffer, release folder with LICENSE
LoadPlugin(G + "/plugins/mvtools2.dll")
LoadPlugin(G + "/plugins/cudafilters.dll")
LoadPlugin(G + "/plugins/splatfps.dll")
# optional: NVENC motion vectors (uc_qtgmc_nvenc / uc_frc_nvenc); needs mvtools_gpu.dll and mvtools_nvhw.dll in the same folder
LoadPlugin(G + "/plugins/nvencmv.dll")
LoadPlugin(CC + "/CudaConvolution.dll")
LoadPlugin(FF + "/MaskTools/x64/masktools2.dll")
LoadPlugin(FF + "/RgTools/x64/RgTools.dll")
LoadPlugin(FF + "/JPSDR/x64/plugins_JPSDR.dll")
LoadPlugin(FF + "/NNEDI3CL/NNEDI3CL.dll")
LoadPlugin(FF + "/bwdif/x64/BWDIF.dll")
LoadPlugin(FF + "/yadif17/x64/yadifmod2.dll")
LoadPlugin(FF + "/avsresize/x64/avsresize.dll")
Import(G + "/scripts/Zs_RF_Shared.avsi")
Import(G + "/scripts/QTGMC_gpu.avsi")
