// Optional C++17 helper for plugins that use mvgpu_frames.h: finds the library, and repeats a run whose inputs were
// dropped from GPU memory. Copy it together with mvgpu_frames.h; it needs nothing else.
#ifndef MVGPU_HELPER_HPP
#define MVGPU_HELPER_HPP

#include "mvgpu_frames.h"

#include <cstdlib>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace mvgpu
{
  namespace detail
  {
#ifdef _WIN32
    inline std::wstring folder_of(HMODULE m)
    {
      std::wstring p(32768, L'\0');
      const DWORD n = GetModuleFileNameW(m, &p[0], (DWORD)p.size());
      p.resize(n < p.size() ? n : 0);
      const size_t s = p.find_last_of(L"\\/");
      return s == std::wstring::npos ? std::wstring() : p.substr(0, s + 1);
    }
    inline void *open_library()
    {
      const wchar_t *const name = L"mvtools_gpu.dll";
      if (HMODULE m = GetModuleHandleW(name))
        return (void *)m;
      // the folder of the mvtools plugins when the script has loaded them, then the folder of this plugin
      std::vector<std::wstring> dirs;
      for (const wchar_t *p : { L"mvtools2.dll", L"cudafilters.dll" })
        if (HMODULE m = GetModuleHandleW(p))
          dirs.push_back(folder_of(m));
      HMODULE self = nullptr;
      if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            (LPCWSTR)(void *)&open_library, &self))
        dirs.push_back(folder_of(self));
      DWORD mode = 0;
      const BOOL set = SetThreadErrorMode(SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX, &mode); // no message box
      HMODULE m = nullptr;
      for (const std::wstring &d : dirs)
        if (!m && !d.empty())
          m = LoadLibraryW((d + name).c_str());
      if (set)
        SetThreadErrorMode(mode, nullptr);
      return (void *)m;
    }
    inline void *symbol(void *lib, const char *name) { return (void *)GetProcAddress((HMODULE)lib, name); }
#else
    inline std::string folder_of(const void *addr)
    {
      Dl_info i;
      if (!dladdr(addr, &i) || !i.dli_fname)
        return std::string();
      const std::string p = i.dli_fname;
      const size_t s = p.rfind('/');
      return s == std::string::npos ? std::string() : p.substr(0, s + 1);
    }
    inline void *open_library()
    {
      const char *const name = "libmvtools_gpu.so";
      if (void *m = dlopen(name, RTLD_NOW | RTLD_NOLOAD))
        return m;
      std::vector<std::string> dirs;
      for (const char *p : { "libmvtools2.so", "libcudafilters.so" })
        if (void *m = dlopen(p, RTLD_NOW | RTLD_NOLOAD))
        {
          if (void *f = dlsym(m, "AvisynthPluginInit3"))
            dirs.push_back(folder_of(f));
          dlclose(m);
        }
      dirs.push_back(folder_of((const void *)&open_library));
      for (const std::string &d : dirs)
        if (void *m = d.empty() ? nullptr : dlopen((d + name).c_str(), RTLD_NOW | RTLD_LOCAL))
          return m;
      return nullptr;
    }
    inline void *symbol(void *lib, const char *name) { return dlsym(lib, name); }
#endif

    struct Loaded
    {
      const MvgpuApi *api = nullptr;
      std::string why;
      Loaded()
      {
        if (std::getenv("MVTOOLS_GPU_DISABLE"))
        {
          why = "disabled by the environment variable MVTOOLS_GPU_DISABLE";
          return;
        }
        void *lib = open_library();
        if (!lib)
        {
          why = "mvtools_gpu was not found: load mvtools2 before this filter is used, or put this plugin into its folder";
          return;
        }
        const auto get = (MvgpuGetApiFn)symbol(lib, MVGPU_GET_API_NAME);
        if (!get)
          why = "this mvtools_gpu is too old: it has no interface for other plugins";
        else if (!(api = get(MVGPU_VERSION)))
          why = "this mvtools_gpu has another version of the interface for other plugins (this plugin needs "
            + std::to_string(MVGPU_VERSION >> 16) + "." + std::to_string(MVGPU_VERSION & 0xffff) + ")";
      }
    };
  }

  // The functions, null when the library cannot be used (why says it). Call it when a filter is made, not when the plugin
  // is loaded: then every plugin of the script is there, and the library is the one mvtools uses.
  inline const MvgpuApi *api(std::string *why = nullptr)
  {
    static const detail::Loaded l;
    if (why)
      *why = l.why;
    return l.api;
  }

  // run with inputs that may be gone. again(i, frame) gives input i once more (0 or an error): remake it, or upload it
  // when the plugin uploaded it. The inputs are then pinned one by one, so that making one cannot drop another.
  template <class Again>
  int run(const MvgpuApi *a, MvgpuRun r, MvgpuFrame *out, Again again)
  {
    int rc = a->run(&r, out);
    if (rc != MVGPU_E_GONE)
      return rc;
    std::vector<MvgpuFrame> in(r.in, r.in + r.n_in);
    struct Pins
    {
      const MvgpuApi *a;
      std::vector<MvgpuFrame> f;
      ~Pins()
      {
        for (const MvgpuFrame &x : f)
          a->unpin(&x);
      }
    } pins{ a, {} };
    pins.f.reserve(in.size());
    for (int i = 0; i < r.n_in; i++)
    {
      if ((rc = a->pin(&in[i])) == MVGPU_E_GONE)
      {
        const uint64_t old = in[i].id;
        MvgpuFrame f = in[i];
        if ((rc = again(i, f)) == 0 && (rc = a->pin(&f)) == 0)
          for (int k = i; k < r.n_in; k++) // the same frame may be there more than once
            if (in[k].id == old)
              in[k] = f;
      }
      if (rc)
        return rc;
      pins.f.push_back(in[i]);
    }
    r.in = in.data();
    return a->run(&r, out);
  }
}

#endif
