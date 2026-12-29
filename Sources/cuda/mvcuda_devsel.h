// Device choice of the GPU libraries (mvtools_cuda: CUDA, mvtools_gpu: Vulkan), shared by both: which of the backend's
// devices is used, from (in this order) the script function GpuDevice() (mvcuda_device_select), the library's environment
// variable (MVCUDA_DEVICE / MVG_VK_DEVICE), else the automatic choice of the backend. A device is named by its number in
// the backend's list or by text: a part of its name (case-insensitive; must match one device only) or its PCI address
// ("01:00.0", optionally with the domain "0000:01:00.0"). GpuDevice() says which of the two it passes (its argument
// type: int = number, string = text); the environment variable is text, all digits there are a number. The choice is
// fixed when the library creates the device (its first real use); listing the devices does not fix it. The line
// "mvtools gpu: using device ..." on stderr is printed only when asked for (GpuDevice(log="stderr"), MVTOOLS_GPU_LOG,
// MVG_VK_LOG).
#ifndef MVCUDA_DEVSEL_H
#define MVCUDA_DEVSEL_H

#include "mvcuda.h"

#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace mvdevsel
{
  struct Dev
  {
    std::string name, pci, driver, why; // why: "" = usable
    unsigned atomics = 0; // Vulkan: what float_atomics (mvg_vk.cpp) says
    int type = MVCUDA_DEVTYPE_OTHER;
    unsigned long long total = 0, free = MVCUDA_VRAM_UNKNOWN;
  };

  inline std::string lower(std::string s)
  {
    for (auto &c : s)
      c = (char)std::tolower((unsigned char)c);
    return s;
  }

  inline std::string trim(const std::string &s)
  {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace((unsigned char)s[a]))
      a++;
    while (b > a && std::isspace((unsigned char)s[b - 1]))
      b--;
    return s.substr(a, b - a);
  }

  // "bb:dd.f" from a PCI address as the user may write it ("0000:01:00.0", "1:0.0", "01:00"); "" when s is none
  inline std::string pci_norm(const std::string &s)
  {
    std::vector<unsigned> part;
    unsigned fn = 0;
    bool has_fn = false;
    size_t i = 0;
    while (i <= s.size())
    {
      size_t j = i;
      while (j < s.size() && std::isxdigit((unsigned char)s[j]))
        j++;
      if (j == i || j - i > 4)
        return "";
      const unsigned v = (unsigned)std::stoul(s.substr(i, j - i), nullptr, 16);
      if (j == s.size())
      {
        part.push_back(v);
        break;
      }
      if (s[j] == ':')
        part.push_back(v);
      else if (s[j] == '.')
      {
        part.push_back(v);
        // the function: one digit 0..7 at the end
        if (j + 2 != s.size() || s[j + 1] < '0' || s[j + 1] > '7')
          return "";
        fn = (unsigned)(s[j + 1] - '0');
        has_fn = true;
        break;
      }
      else
        return "";
      i = j + 1;
    }
    if (part.size() == 3) // domain:bus:device
      part.erase(part.begin());
    if (part.size() != 2 || part[0] > 255 || part[1] > 31)
      return "";
    char b[16];
    std::snprintf(b, sizeof b, "%02x:%02x.%u", part[0], part[1], has_fn ? fn : 0u);
    return b;
  }

  inline std::string describe(const std::vector<Dev> &d, int i)
  {
    return std::to_string(i) + " \"" + d[i].name + "\"" + (d[i].pci.empty() ? "" : " (PCI " + d[i].pci + ")");
  }

  inline std::string all_devices(const std::vector<Dev> &d)
  {
    if (d.empty())
      return "there is no device";
    std::string s = "the devices are ";
    for (int i = 0; i < (int)d.size(); i++)
      s += (i ? ", " : "") + describe(d, i);
    return s;
  }

  // all digits (the environment variables: a device number, else a part of the name or a PCI address)
  inline bool all_digits(const std::string &s)
  {
    if (s.empty())
      return false;
    for (char c : s)
      if (!std::isdigit((unsigned char)c))
        return false;
    return true;
  }

  // The device spec names, or -1 with the message in err ("<who>: ..."). number: spec is a device number (decimal,
  // maybe negative); else a part of the name or a PCI address. Unusable devices are an error too.
  inline int find(const std::vector<Dev> &d, const std::string &spec_in, bool number, const std::string &who,
    std::string &err)
  {
    const std::string spec = trim(spec_in);
    if (spec.empty())
    {
      err = who + ": no device given; " + all_devices(d);
      return -1;
    }
    int idx = -1;
    if (number)
    {
      const bool neg = spec[0] == '-';
      const std::string mag = neg ? spec.substr(1) : spec;
      if (neg || !all_digits(mag) || mag.size() > 9 || (idx = std::stoi(mag)) >= (int)d.size())
      {
        err = who + ": there is no device " + spec + "; " + all_devices(d);
        return -1;
      }
    }
    else
    {
      std::vector<int> hit;
      const std::string pci = pci_norm(spec);
      const bool fn_given = spec.find('.') != std::string::npos;
      if (!pci.empty())
      {
        for (int i = 0; i < (int)d.size(); i++)
          if (!d[i].pci.empty() && (fn_given ? d[i].pci == pci : d[i].pci.compare(0, 5, pci, 0, 5) == 0))
            hit.push_back(i);
      }
      if (hit.empty())
      {
        const std::string l = lower(spec);
        for (int i = 0; i < (int)d.size(); i++)
          if (lower(d[i].name).find(l) != std::string::npos)
            hit.push_back(i);
      }
      if (hit.empty())
      {
        err = who + ": no device matches \"" + spec + "\"; " + all_devices(d);
        return -1;
      }
      if (hit.size() > 1)
      {
        err = who + ": \"" + spec + "\" matches " + std::to_string(hit.size()) + " devices: ";
        for (size_t k = 0; k < hit.size(); k++)
          err += (k ? ", " : "") + describe(d, hit[k]);
        err += "; name the device by its number or its PCI address";
        return -1;
      }
      idx = hit[0];
    }
    if (!d[idx].why.empty())
    {
      err = who + ": device " + describe(d, idx) + " cannot be used: " + d[idx].why;
      return -1;
    }
    return idx;
  }

  inline void copy_str(char *dst, size_t n, const std::string &s)
  {
    if (!dst || !n)
      return;
    std::snprintf(dst, n, "%s", s.c_str());
  }

  // The choice state of one library. Backend hooks: the device list, the environment variable and the automatic rule.
  struct Chooser
  {
    std::mutex m;
    int sel = -1;            // GpuDevice()'s device
    std::string sel_by;      // "GpuDevice(1)"
    int used = -1;           // the device created (the choice is fixed)
    std::string used_by;     // how it was chosen
    std::string env_name;    // MVCUDA_DEVICE / MVG_VK_DEVICE
    std::string backend;     // "CUDA" / "Vulkan" (the "using device" line)
    bool env_reported = false;
    std::atomic<bool> log_asked{ false }; // GpuDevice(log="stderr")
    bool announced = false;  // the "using device" line was printed

    // The device to use now: index, and how it was chosen ("chosen by GpuDevice(0)", "chosen by MVG_VK_DEVICE=1",
    // "automatic choice: <auto_text>"); -1 with err when there is none. Caller holds m. auto_pick: the backend's rule.
    template <typename AutoPick>
    int resolve(const std::vector<Dev> &d, std::string &by, std::string &err, AutoPick auto_pick)
    {
      if (used >= 0)
      {
        by = used_by;
        return used;
      }
      if (sel >= 0 && sel < (int)d.size())
      {
        by = "chosen by " + sel_by;
        return sel;
      }
      const char *e = std::getenv(env_name.c_str());
      if (e && *e)
      {
        const int i = find(d, e, all_digits(trim(e)), env_name + "=" + e, err);
        if (i >= 0)
          by = "chosen by " + env_name + "=" + e;
        return i;
      }
      std::string text;
      const int i = auto_pick(d, text);
      if (i < 0)
      {
        std::string reasons;
        for (int k = 0; k < (int)d.size(); k++)
          reasons += (reasons.empty() ? "" : "; ") + d[k].name + ": " + d[k].why;
        err = d.empty() ? "no device" : "no suitable device (" + reasons + ")";
        return -1;
      }
      by = "automatic choice: " + text;
      return i;
    }

    // GpuDevice(spec): flags MVCUDA_DEVSEL_*; spec nullptr = no device (only the flags); who = "GpuDevice(1)" for the
    // messages. 0 or -1 with err.
    int select(const std::vector<Dev> &d, const char *spec, int flags, const char *who_c, std::string &err)
    {
      const std::string who = who_c && *who_c ? who_c : "GpuDevice";
      int i = -1;
      if (spec)
      {
        i = find(d, spec, (flags & MVCUDA_DEVSEL_NUMBER) != 0, who, err);
        if (i < 0)
          return -1;
      }
      int late = -1; // the device is in use already and the line was asked for now: print it now
      std::string late_by;
      {
        std::lock_guard<std::mutex> lk(m);
        if (i >= 0 && used >= 0 && used != i)
        {
          err = who + ": the GPU is already in use on device " + describe(d, used) +
            "; put GpuDevice() before the first GPU filter";
          return -1;
        }
        if (i >= 0 && sel >= 0 && sel != i)
        {
          err = who + ": " + sel_by + " chose device " + describe(d, sel) + " already; a process uses one GPU";
          return -1;
        }
        if (i >= 0 && sel < 0)
        {
          sel = i;
          sel_by = who;
        }
        if (flags & MVCUDA_DEVSEL_LOG)
        {
          log_asked = true;
          if (used >= 0 && used < (int)d.size())
            late = used, late_by = used_by;
        }
      }
      if (late >= 0)
        announce(d, late, late_by);
      return 0;
    }

    // the "using device" line is asked for: GpuDevice(log="stderr") or a debug environment variable
    bool log_on() const
    {
      auto on = [](const char *n) {
        const char *e = std::getenv(n);
        return e && *e && std::strcmp(e, "0") != 0;
      };
      return log_asked || on("MVTOOLS_GPU_LOG") || on("MVG_VK_LOG");
    }

    // the device is being created: the choice is fixed (caller holds m)
    void take(int i, const std::string &by)
    {
      used = i;
      used_by = by;
    }

    // the one line about the device in use (when it is created, or later when asked for then), once and only when
    // asked for (log_on); caller does not hold m
    void announce(const std::vector<Dev> &d, int i, const std::string &by)
    {
      if (!log_on())
        return;
      {
        std::lock_guard<std::mutex> lk(m);
        if (announced)
          return;
        announced = true;
      }
      std::fprintf(stderr, "mvtools gpu: using device %d \"%s\" (%s%s%s), %s\n", i, d[i].name.c_str(), backend.c_str(),
        d[i].pci.empty() ? "" : ", PCI ", d[i].pci.c_str(), by.c_str());
      std::fflush(stderr);
    }

    // the environment variable names no usable device: said once (the library then reports no device)
    void report_env_error(const std::string &err)
    {
      if (env_reported)
        return;
      env_reported = true;
      std::fprintf(stderr, "mvtools gpu: %s\n", err.c_str());
    }

    // mvcuda_device_list from the list d (info: the backend line already filled in)
    template <typename AutoPick>
    int list(const std::vector<Dev> &d, MvCudaDeviceListInfo *info, MvCudaDeviceEntry *out, int max, AutoPick auto_pick)
    {
      if (info)
      {
        std::lock_guard<std::mutex> lk(m);
        std::string by, err;
        info->chosen = resolve(d, by, err, auto_pick);
        info->in_use = used >= 0;
        copy_str(info->chosen_by, sizeof info->chosen_by, by);
        copy_str(info->error, sizeof info->error, info->chosen < 0 ? err : std::string());
      }
      for (int i = 0; out && i < (int)d.size() && i < max; i++)
      {
        MvCudaDeviceEntry &o = out[i];
        std::memset(&o, 0, sizeof o);
        copy_str(o.name, sizeof o.name, d[i].name);
        copy_str(o.pci, sizeof o.pci, d[i].pci);
        copy_str(o.driver, sizeof o.driver, d[i].driver);
        copy_str(o.unusable, sizeof o.unusable, d[i].why);
        o.type = d[i].type;
        o.vram_total = d[i].total;
        o.vram_free = d[i].free;
      }
      return (int)d.size();
    }
  };
}

#endif
