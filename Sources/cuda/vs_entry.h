// VapourSynth entry points of the plugins. The filters run unchanged through mvtools_vsbridge, a small AviSynth+ host
// for VapourSynth that lives in its own library next to the plugin: the plugin's VapourSynthPluginInit2 only opens the
// bridge and hands it AvisynthPluginInit3. Under AviSynth+ it is never called.
//
// The bridge is loaded lazily and checked like every optional library (dyn_lib.h): when it is missing or broken the
// namespace stays empty and the reason goes to stderr; VapourSynth itself keeps working.

#pragma once

#include "avisynth.h"
#include "dyn_lib.h"
#include <VapourSynth4.h>

#include <cstdio>

extern "C" __declspec(dllexport) const char *__stdcall AvisynthPluginInit3(IScriptEnvironment *env,
                                                                           const AVS_Linkage *const vectors);

namespace vsentry
{
  // Registers this library's filters in the VapourSynth namespace ns of plugin; who names the plugin in the messages.
  // static: every plugin library keeps its own copy, bound to its own AvisynthPluginInit3.
  static inline void register_filters(VSPlugin *plugin, const VSPLUGINAPI *vspapi, const char *who, const char *ns)
  {
    const std::filesystem::path lib_path =
        dynlib::module_dir(reinterpret_cast<const void *>(&AvisynthPluginInit3)) / dynlib::vsbridge_lib_name;
    void *lib = dynlib::open(lib_path);
    if (!lib)
    {
      fprintf(stderr, "%s: VapourSynth namespace %s is empty: cannot load %s (%s)\n", who, ns,
              lib_path.string().c_str(), dynlib::last_error().c_str());
      return;
    }
    typedef int (*RegisterFn)(int abi, VSPlugin *plugin, const VSPLUGINAPI *vspapi, void *init3, char *err, int errlen);
    RegisterFn reg = reinterpret_cast<RegisterFn>(dynlib::symbol(lib, "mvbridge_register_functions"));
    if (!reg)
    {
      fprintf(stderr, "%s: VapourSynth namespace %s is empty: %s has no mvbridge_register_functions\n", who, ns,
              lib_path.string().c_str());
      return;
    }
    char err[1024] = {};
    if (reg(1, plugin, vspapi, reinterpret_cast<void *>(&AvisynthPluginInit3), err, (int)sizeof(err)))
      fprintf(stderr, "%s: VapourSynth namespace %s: %s\n", who, ns, err);
  }
}
