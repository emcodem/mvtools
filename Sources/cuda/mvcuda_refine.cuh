// Host-side limits of the GPU PlaneOfBlocks search (Refine and everything it calls): the search types the kernels
// implement and the largest search parameter per type. The device search itself is Slang (refine / refine_next of
// Sources/slang/mvc_search.slang, used by search_fix, search_wave and search_recalc); it groups the candidates of one
// fixed centre into batches of at most MAX_BATCH, which it evaluates in parallel and folds in the CPU's order.
// SearchType values are those of SearchType.h.

#pragma once

namespace mvc_refine
{
  enum
  {
    S_ONETIME = 1, S_NSTEP = 2, S_LOGARITHMIC = 4, S_EXHAUSTIVE = 8, S_HEX2 = 16, S_UMH = 32, S_HORIZONTAL = 64, S_VERTICAL = 128
  };

  // largest number of candidates of one batch (UMH with search range 24: cross 48 + 6 grid rings of 16); the same value
  // as MAX_BATCH of mvc_search.slang
  enum { MAX_BATCH = 160 };

  // search types the GPU search implements
  inline bool supported_type(int t)
  {
    return t == S_ONETIME || t == S_NSTEP || t == S_LOGARITHMIC || t == S_EXHAUSTIVE || t == S_HEX2 || t == S_UMH
      || t == S_HORIZONTAL || t == S_VERTICAL;
  }

  // largest search parameter accepted for a type (keeps the work per block bounded). Exhaustive radii above 3 are cut
  // into consecutive batches of at most MAX_BATCH; 64 = 16640 candidates per block.
  inline int max_param(int t)
  {
    return t == S_EXHAUSTIVE ? 64 : 24;
  }
}
