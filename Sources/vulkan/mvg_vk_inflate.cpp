// The SPIR-V of a kernel table entry (mvg_vk_kernels.h): stored as is, or compressed at build time with raw deflate
// (RFC 1951, tools/slang_spv.py --deflate) and inflated here when the pipeline is made. A small, plain decoder (no
// library): stored, fixed-Huffman and dynamic-Huffman blocks, canonical codes decoded bit by bit per length.
#include "mvg_vk_kernels.h"

#include <cstring>
#include <vector>

namespace
{
  struct Bits
  {
    const uint8_t *p;
    size_t n, pos = 0; // pos in bytes
    uint32_t buf = 0;
    int cnt = 0;
    bool bad = false;
    int need(int k) // k <= 24 bits, LSB first
    {
      while (cnt < k)
      {
        if (pos >= n)
        {
          bad = true;
          return 0;
        }
        buf |= (uint32_t)p[pos++] << cnt;
        cnt += 8;
      }
      const int v = (int)(buf & ((1u << k) - 1));
      buf >>= k;
      cnt -= k;
      return v;
    }
  };

  // canonical Huffman code: count[len] codes of each length, symbols in code order
  struct Huff
  {
    short count[16];
    short sym[320];
  };

  // false: the lengths over-subscribe the code (incomplete codes are allowed, as zlib allows a single distance code)
  bool build(Huff &h, const short *len, int n)
  {
    std::memset(h.count, 0, sizeof h.count);
    for (int s = 0; s < n; s++)
      h.count[len[s]]++;
    if (h.count[0] == n)
      return true;
    int left = 1;
    for (int l = 1; l < 16; l++)
    {
      left <<= 1;
      left -= h.count[l];
      if (left < 0)
        return false;
    }
    short offs[16];
    offs[1] = 0;
    for (int l = 1; l < 15; l++)
      offs[l + 1] = (short)(offs[l] + h.count[l]);
    for (int s = 0; s < n; s++)
      if (len[s])
        h.sym[offs[len[s]]++] = (short)s;
    return true;
  }

  int decode(Bits &b, const Huff &h)
  {
    int code = 0, first = 0, index = 0;
    for (int l = 1; l < 16; l++)
    {
      code |= b.need(1);
      if (b.bad)
        return -1;
      const int c = h.count[l];
      if (code - c < first)
        return h.sym[index + (code - first)];
      index += c;
      first += c;
      first <<= 1;
      code <<= 1;
    }
    return -1;
  }

  const short LBASE[29] = { 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
    131, 163, 195, 227, 258 };
  const short LEXT[29] = { 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0 };
  const short DBASE[30] = { 1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577 };
  const short DEXT[30] = { 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13 };

  bool codes(Bits &b, std::vector<uint8_t> &out, const Huff &lc, const Huff &dc)
  {
    for (;;)
    {
      int s = decode(b, lc);
      if (s < 0)
        return false;
      if (s < 256)
        out.push_back((uint8_t)s);
      else if (s == 256)
        return true;
      else
      {
        s -= 257;
        if (s >= 29)
          return false;
        const int len = LBASE[s] + b.need(LEXT[s]);
        const int d = decode(b, dc);
        if (d < 0 || d >= 30)
          return false;
        const size_t dist = (size_t)DBASE[d] + (size_t)b.need(DEXT[d]);
        if (b.bad || dist > out.size())
          return false;
        const size_t from = out.size() - dist;
        for (int i = 0; i < len; i++)
          out.push_back(out[from + i]);
      }
    }
  }

  bool inflate(const uint8_t *src, size_t n, std::vector<uint8_t> &out)
  {
    Bits b{ src, n };
    int last;
    do
    {
      last = b.need(1);
      const int type = b.need(2);
      if (b.bad)
        return false;
      if (type == 0)
      {
        b.buf = 0;
        b.cnt = 0; // to the byte boundary
        if (b.pos + 4 > n)
          return false;
        const unsigned len = src[b.pos] | (src[b.pos + 1] << 8), nlen = src[b.pos + 2] | (src[b.pos + 3] << 8);
        b.pos += 4;
        if (len != (~nlen & 0xffffu) || b.pos + len > n)
          return false;
        out.insert(out.end(), src + b.pos, src + b.pos + len);
        b.pos += len;
      }
      else if (type == 1)
      {
        struct Fixed
        {
          Huff lc, dc;
          Fixed()
          {
            short l[288];
            int s = 0;
            for (; s < 144; s++) l[s] = 8;
            for (; s < 256; s++) l[s] = 9;
            for (; s < 280; s++) l[s] = 7;
            for (; s < 288; s++) l[s] = 8;
            build(lc, l, 288);
            for (s = 0; s < 30; s++) l[s] = 5;
            build(dc, l, 30);
          }
        };
        static const Fixed f; // (thread-safe initialisation)
        if (!codes(b, out, f.lc, f.dc))
          return false;
      }
      else if (type == 2)
      {
        const int nlen = b.need(5) + 257, ndist = b.need(5) + 1, ncode = b.need(4) + 4;
        if (b.bad || nlen > 286 || ndist > 30)
          return false;
        static const short order[19] = { 16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15 };
        short l[320] = {};
        for (int i = 0; i < ncode; i++)
          l[order[i]] = (short)b.need(3);
        Huff lc, dc;
        if (!build(lc, l, 19))
          return false;
        int i = 0;
        while (i < nlen + ndist)
        {
          int s = decode(b, lc);
          if (s < 0)
            return false;
          if (s < 16)
            l[i++] = (short)s;
          else
          {
            short v = 0;
            int rep;
            if (s == 16)
            {
              if (i == 0)
                return false;
              v = l[i - 1];
              rep = 3 + b.need(2);
            }
            else if (s == 17)
              rep = 3 + b.need(3);
            else
              rep = 11 + b.need(7);
            if (b.bad || i + rep > nlen + ndist)
              return false;
            while (rep--)
              l[i++] = v;
          }
        }
        if (l[256] == 0 || !build(lc, l, nlen) || !build(dc, l + nlen, ndist))
          return false;
        if (!codes(b, out, lc, dc))
          return false;
      }
      else
        return false;
    } while (!last);
    return true;
  }
}

namespace mvg
{
  namespace vk
  {
    const uint32_t *kernel_spv(const KernelInfo &k, std::vector<uint32_t> &store)
    {
      if (k.spv || !k.z)
        return k.spv;
      std::vector<uint8_t> bytes;
      bytes.reserve(k.words * 4);
      if (!inflate(k.z, k.zbytes, bytes) || bytes.size() != k.words * 4)
        return nullptr;
      store.resize(k.words);
      std::memcpy(store.data(), bytes.data(), bytes.size());
      return store.data();
    }
  }
}
