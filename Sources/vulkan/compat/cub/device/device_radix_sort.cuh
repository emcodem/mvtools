// cub::DeviceRadixSort::SortPairs for the Vulkan backend of mvg: a stable sort by the key bits [begin_bit, end_bit),
// as cub's radix sort gives. Runs on the host (the stream is waited for, keys and values go down and back up); only
// the exact variant of SplatFps uses it (ordered splat sums), a test mode where speed does not matter.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <numeric>
#include <vector>

namespace cub
{
  struct DeviceRadixSort
  {
    template <class K, class V>
    static cudaError_t SortPairs(void *temp, size_t &temp_bytes, const K *keys_in, K *keys_out, const V *vals_in,
      V *vals_out, int n, int begin_bit = 0, int end_bit = (int)sizeof(K) * 8, cudaStream_t st = nullptr)
    {
      if (!temp)
      {
        temp_bytes = 256;
        return cudaSuccess;
      }
      if (n <= 0)
        return cudaSuccess;
      std::vector<K> k(n);
      std::vector<V> v(n);
      cudaError_t e = cudaMemcpyAsync(k.data(), keys_in, sizeof(K) * n, cudaMemcpyDeviceToHost, st);
      if (e == cudaSuccess)
        e = cudaMemcpyAsync(v.data(), vals_in, sizeof(V) * n, cudaMemcpyDeviceToHost, st);
      if (e != cudaSuccess)
        return e;
      const int bits = end_bit - begin_bit;
      const unsigned long long mask = bits >= 64 ? ~0ull : ((1ull << bits) - 1);
      std::vector<int> order(n);
      std::iota(order.begin(), order.end(), 0);
      std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return (((unsigned long long)k[a] >> begin_bit) & mask) < (((unsigned long long)k[b] >> begin_bit) & mask);
      });
      std::vector<K> ko(n);
      std::vector<V> vo(n);
      for (int i = 0; i < n; i++)
      {
        ko[i] = k[order[i]];
        vo[i] = v[order[i]];
      }
      e = cudaMemcpyAsync(keys_out, ko.data(), sizeof(K) * n, cudaMemcpyHostToDevice, st);
      if (e == cudaSuccess)
        e = cudaMemcpyAsync(vals_out, vo.data(), sizeof(V) * n, cudaMemcpyHostToDevice, st);
      return e;
    }
  };
}
