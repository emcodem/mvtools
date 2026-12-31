// VapourSynth entry point of mvtools2 (namespace mvpf).
// How the filters reach VapourSynth: vs_entry.h.

#include "cuda/vs_entry.h"

VS_EXTERNAL_API(void) VapourSynthPluginInit2(VSPlugin *plugin, const VSPLUGINAPI *vspapi)
{
  vspapi->configPlugin("com.pinterf.mvtools2", "mvpf", "MVTools2 (pinterf) for VapourSynth via mvtools_vsbridge",
                       VS_MAKE_VERSION(2, 754), VAPOURSYNTH_API_VERSION, 0, plugin);
  vsentry::register_filters(plugin, vspapi, "mvtools2", "mvpf");
}
