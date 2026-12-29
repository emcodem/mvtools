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

    // optional device features a kernel's SPIR-V needs (KernelInfo::needs, from the module's capabilities: written by
    // slang_spv.py, which fails on a capability it does not know). Capabilities every device the backend accepts has
    // (Vulkan 1.3 core, 8 / 16-bit integers and storage, buffer device addresses) need no bit.
    enum Need : uint32_t
    {
      NEED_FLOAT16 = 1u << 0,        // shaderFloat16
      NEED_INT64 = 1u << 1,          // shaderInt64
      NEED_FLOAT64 = 1u << 2,        // shaderFloat64
      NEED_SG_VOTE = 1u << 3,        // subgroup operations (compute stage) ...
      NEED_SG_ARITH = 1u << 4,
      NEED_SG_BALLOT = 1u << 5,
      NEED_SG_SHUFFLE = 1u << 6,
      NEED_SG_SHUFFLE_REL = 1u << 7,
      NEED_SG_CLUSTERED = 1u << 8,
      NEED_SG_QUAD = 1u << 9,
      NEED_COOP_MATRIX = 1u << 10,   // VK_KHR_cooperative_matrix (the shape the backend checks)
      NEED_VMM = 1u << 11,           // vulkanMemoryModel
      NEED_VMM_DEVICE = 1u << 12,    // vulkanMemoryModelDeviceScope
      NEED_CLOCK = 1u << 13,         // shaderSubgroupClock (phase-timer builds)
      NEED_AF32 = 1u << 14,          // shaderBufferFloat32AtomicAdd (AMD: from RDNA3 on)
      NEED_AF32_XCHG = 1u << 15,     // shaderBufferFloat32Atomics (the builds with MVG_NO_AF32)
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
      uint32_t needs; // Need bits
    };

    struct KernelTable
    {
      // sorted by name; a name may occur twice: a kernel that uses 16-bit floats (or float atomic adds), then its build
      // for devices without them (find_kernel takes the first one the device can run)
      const KernelInfo *k;
      int n;
    };

    // the SPIR-V words of k: k.spv, or k.z inflated into store (mvg_vk_inflate.cpp); null when k has none or the data
    // is damaged
    const uint32_t *kernel_spv(const KernelInfo &k, std::vector<uint32_t> &store);
  }
}
