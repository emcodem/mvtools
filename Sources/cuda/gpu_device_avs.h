// The script functions GpuDevice() and GpuDeviceList() of the GPU plugins (mvtools2, cudafilters, splatfps,
// CudaConvolution): each plugin registers the same two functions, which talk to the one GPU library of the process
// (dynlib::open_gpu: mvtools_cuda or mvtools_gpu) through its device-choice entries (mvcuda.h, API 38).
//
//   GpuDevice(x, log)     the GPU this process uses: x int = device number, x string = part of the name or PCI address
//                         ("01:00.0"). Must come before the first GPU filter; the same device again is fine. Returns the
//                         number. log="stderr": print the "mvtools gpu: using device ..." line (default "": silent);
//                         without x only that (the automatic / environment choice stays).
//   GpuDeviceList()       a clip showing the backend and its devices (like Version()); text=true: the text as a string.
//                         The list also goes to stderr (stdout may carry the video).
//
// Include after avisynth.h; call gpudev::register_functions(env) from AvisynthPluginInit3.
#ifndef GPU_DEVICE_AVS_H
#define GPU_DEVICE_AVS_H

#include "dyn_lib.h"
#include "mvcuda.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <string>
#include <vector>

namespace gpudev
{
  struct Lib
  {
    const char *name = nullptr;
    int (*list)(MvCudaDeviceListInfo *, MvCudaDeviceEntry *, int) = nullptr;
    int (*select)(const char *, int, const char *, char *, int) = nullptr;
    std::string why; // why list / select are missing
  };

  inline void module_anchor() {}

  // the GPU library of the process (the same choice as the plugin's filters)
  inline const Lib &lib()
  {
    static const Lib l = [] {
      Lib r;
      const std::filesystem::path dir = dynlib::module_dir(reinterpret_cast<const void *>(&module_anchor));
      if (dir.empty())
      {
        r.why = "the plugin folder could not be determined";
        return r;
      }
      void *h = dynlib::open_gpu(dir, &r.name);
      if (!h)
      {
        r.why = !dynlib::gpu_open_error().empty() ? dynlib::gpu_open_error()
          : std::string(r.name ? r.name : "the GPU library") + " was not found in the plugin folder or could not be loaded";
        return r;
      }
      auto version = reinterpret_cast<int (*)()>(dynlib::symbol(h, "mvcuda_api_version"));
      r.list = reinterpret_cast<decltype(r.list)>(dynlib::symbol(h, "mvcuda_device_list"));
      r.select = reinterpret_cast<decltype(r.select)>(dynlib::symbol(h, "mvcuda_device_select"));
      if (!version || version() < 38 || !r.list || !r.select)
      {
        r.list = nullptr;
        r.select = nullptr;
        r.why = std::string(r.name) + " is too old for the device choice (needs API 38): use the DLLs of one release together";
      }
      return r;
    }();
    return l;
  }

  inline std::string gb(unsigned long long b)
  {
    if (b == MVCUDA_VRAM_UNKNOWN)
      return "-";
    char s[32];
    std::snprintf(s, sizeof s, "%.1f GB", b / 1073741824.0);
    return s;
  }

  inline const char *type_name(int t)
  {
    switch (t)
    {
    case MVCUDA_DEVTYPE_DISCRETE: return "discrete";
    case MVCUDA_DEVTYPE_INTEGRATED: return "integrated";
    case MVCUDA_DEVTYPE_VIRTUAL: return "virtual";
    case MVCUDA_DEVTYPE_CPU: return "cpu";
    default: return "other";
    }
  }

  inline std::string pad(const std::string &s, size_t w, bool right = false)
  {
    if (s.size() >= w)
      return s;
    return right ? std::string(w - s.size(), ' ') + s : s + std::string(w - s.size(), ' ');
  }

  // the list as text (lines separated by '\n')
  inline std::string list_text()
  {
    const Lib &l = lib();
    if (!l.list)
      return "mvtools GPU devices: " + l.why;
    MvCudaDeviceListInfo info{};
    int n = l.list(&info, nullptr, 0);
    std::vector<MvCudaDeviceEntry> d((size_t)std::max(n, 0));
    if (n > 0)
      n = std::min(n, l.list(&info, d.data(), n));
    std::string s = std::string("mvtools GPU devices: ") + info.backend + " (" + info.library + ", " + info.version + ")\n";
    if (n <= 0)
      return s + "no device" + (info.error[0] ? std::string(": ") + info.error : std::string()) + "\n";
    const char *hdr[7] = { "#", "name", "VRAM total", "VRAM free", "driver", "PCI", "type" };
    std::vector<std::vector<std::string>> rows;
    rows.push_back(std::vector<std::string>(hdr, hdr + 7));
    for (int i = 0; i < n; i++)
      rows.push_back({ std::to_string(i), d[i].name, gb(d[i].vram_total), gb(d[i].vram_free), d[i].driver[0] ? d[i].driver : "-",
        d[i].pci[0] ? d[i].pci : "-", type_name(d[i].type) });
    size_t w[7] = {};
    for (auto &r : rows)
      for (int c = 0; c < 7; c++)
        w[c] = std::max(w[c], r[c].size());
    for (size_t k = 0; k < rows.size(); k++)
    {
      const int i = (int)k - 1;
      std::string line = i >= 0 && i == info.chosen ? "* " : "  ";
      for (int c = 0; c < 7; c++)
        line += pad(rows[k][c], w[c], c == 0 || c == 2 || c == 3) + (c < 6 ? "  " : "");
      if (i >= 0 && d[i].unusable[0])
        line += std::string("  not usable: ") + d[i].unusable;
      while (!line.empty() && line.back() == ' ')
        line.pop_back();
      s += line + "\n";
    }
    if (info.chosen >= 0)
      s += std::string("* = ") + (info.in_use ? "in use" : "would be used") + ", " + info.chosen_by + "\n";
    else
      s += std::string("no device would be used: ") + info.error + "\n";
    return s;
  }

  inline AVSValue __cdecl fn_list(AVSValue args, void *, IScriptEnvironment *env)
  {
    const std::string t = list_text();
    std::fprintf(stderr, "%s", t.c_str());
    std::fflush(stderr);
    // under the VapourSynth bridge there are no core filters to draw with: the text
    if (args[0].AsBool(false) || !env->FunctionExists("BlankClip") || !env->FunctionExists("Subtitle"))
      return AVSValue(env->SaveString(t.c_str()));
    // one line per text line, as Version() does: Subtitle with lsp takes "\n" (backslash, n) as a line break
    std::string sub;
    int lines = 0;
    size_t cols = 0, cur = 0;
    for (char c : t)
    {
      if (c == '\n')
      {
        sub += "\\n";
        lines++;
        cols = std::max(cols, cur);
        cur = 0;
      }
      else
      {
        sub += c;
        cur++;
      }
    }
    const int size = 18, cw = 11, lh = 20; // Courier New 18: about 11 px per character, 20 px per line
    const int width = ((int)cols * cw + 32 + 7) / 8 * 8, height = (lines * lh + 32 + 7) / 8 * 8;
    const char *bn[6] = { "length", "width", "height", "pixel_type", "fps", "color" };
    AVSValue ba[6] = { 240, width, height, "RGB24", 24, 0x202020 }; // no alpha channel (players would show it)
    AVSValue clip = env->Invoke("BlankClip", AVSValue(ba, 6), bn);
    const char *sn[9] = { nullptr, nullptr, "x", "y", "font", "size", "text_color", "align", "lsp" };
    AVSValue sa[9] = { clip, env->SaveString(sub.c_str()), 16, 16, "Courier New", size, 0xF0F0F0, 7, 0 };
    return env->Invoke("Subtitle", AVSValue(sa, 9), sn);
  }

  inline AVSValue __cdecl fn_select(AVSValue args, void *, IScriptEnvironment *env)
  {
    const Lib &l = lib();
    std::string spec, who;
    int flags = 0;
    const bool given = args[0].Defined();
    // the argument type decides: an int is a device number, a string a part of the name or a PCI address ("5090")
    if (args[0].IsInt())
    {
      spec = std::to_string(args[0].AsInt());
      who = "GpuDevice(" + spec + ")";
      flags |= MVCUDA_DEVSEL_NUMBER;
    }
    else if (given)
    {
      spec = args[0].AsString("");
      who = "GpuDevice(\"" + spec + "\")";
    }
    const std::string log = args[1].AsString("");
    if (!given)
      who = "GpuDevice(log=\"" + log + "\")";
    std::string log_l = log;
    for (char &c : log_l)
      c = (char)std::tolower((unsigned char)c);
    if (log_l == "stderr")
      flags |= MVCUDA_DEVSEL_LOG;
    else if (!log_l.empty())
      env->ThrowError("%s: log=\"%s\" is not known; use log=\"stderr\" (print the device in use) or leave it out "
        "(silent)", who.c_str(), log.c_str());
    if (!l.select)
      env->ThrowError("%s: %s", who.c_str(), l.why.c_str());
    char err[1024] = {};
    if (l.select(given ? spec.c_str() : nullptr, flags, who.c_str(), err, (int)sizeof err) != 0)
      env->ThrowError("%s", err);
    MvCudaDeviceListInfo info{};
    l.list(&info, nullptr, 0);
    return info.chosen;
  }

  inline void register_functions(IScriptEnvironment *env)
  {
    // the string form first: the VapourSynth bridge keeps the first signature of a name (there the device is a part of
    // the name or a PCI address); AviSynth takes either
    env->AddFunction("GpuDevice", "[device]s[log]s", fn_select, nullptr);
    env->AddFunction("GpuDevice", "i[log]s", fn_select, nullptr);
    env->AddFunction("GpuDeviceList", "[text]b", fn_list, nullptr);
  }
}

#endif
