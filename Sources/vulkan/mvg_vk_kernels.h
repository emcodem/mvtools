// The kernels of the Vulkan backend of mvg: SPIR-V of each Slang entry point and its parameter layout, embedded at
// build time (Sources/vulkan/tools/slang_spv.py writes one table per .slang file).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace mvg
{
  namespace vk
  {
    // one entry-point parameter, in the order of the Slang signature (= the order of the mvg::Args list)
    struct KParam
    {
      enum Kind : uint8_t { BUF, VAL, TAB, UBO, TABW, ADDR, ADDRW }; // TABW: a written table (RWBufTab); ADDR / ADDRW: a buffer by device address (RoBuf / RwBuf)
      Kind kind;
      uint16_t a; // BUF / UBO: binding; VAL / TAB / TABW / ADDR / ADDRW: byte offset in the push constants
      uint16_t b; // BUF: 1 = written (RWStructuredBuffer); VAL / UBO: size in bytes; TAB / TABW: byte offset of the table address (the struct is { int n; uint2 *p; }); ADDR / ADDRW: 8
    };

    struct KernelInfo
    {
      const char *name;
      const uint32_t *spv;
      size_t words;
      uint32_t group[3];    // [numthreads(...)]
      uint8_t waves;        // uses wave operations: runs with 32-lane subgroups
      uint16_t push_bytes;  // size of the push-constant block
      uint16_t nparam;
      const KParam *param;
      const char *why; // not null: the entry point is not available on Vulkan (spv null), and why
      const uint8_t *z; // spv null, z not null: the SPIR-V as raw deflate (zbytes bytes; words after inflating)
      uint32_t zbytes;
    };

    struct KernelTable
    {
      const KernelInfo *k; // sorted by name
      int n;
    };

    // the SPIR-V words of k: k.spv, or k.z inflated into store (mvg_vk_inflate.cpp); null when k has none or the data
    // is damaged
    const uint32_t *kernel_spv(const KernelInfo &k, std::vector<uint32_t> &store);
  }
}
