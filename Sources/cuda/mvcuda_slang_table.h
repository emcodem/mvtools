// Device copies of small constant tables for the kernels written in Slang (filter taps, block maps, lookup tables)
#pragma once

#include <cstddef>

namespace mvc_slang
{
  // a device copy of a small constant table, kept for the process lifetime and shared by equal contents; nullptr when
  // out of memory
  const void *dev_table(const void *host, size_t bytes);
}
