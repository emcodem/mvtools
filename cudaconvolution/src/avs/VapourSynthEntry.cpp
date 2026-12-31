// VapourSynth entry point of CudaConvolution (namespace cconv).
// How the filters reach VapourSynth: vs_entry.h.

#include "vs_entry.h"

VS_EXTERNAL_API(void) VapourSynthPluginInit2(VSPlugin *plugin, const VSPLUGINAPI *vspapi)
{
  vspapi->configPlugin("com.pinterf.mvtools2.cudaconvolution", "cconv",
                       "CudaConvolution (convolution resampler: any ratio, interlaced or progressive output) for VapourSynth via mvtools_vsbridge", VS_MAKE_VERSION(1, 0),
                       VAPOURSYNTH_API_VERSION, 0, plugin);
  vsentry::register_filters(plugin, vspapi, "CudaConvolution", "cconv");
}
