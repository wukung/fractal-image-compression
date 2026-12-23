#pragma once

#include "core/DomainSearch.h"

#include <limits>
#include <memory>

namespace fic {

// Approximate nearest-neighbor domain search, after D. Saupe, "Accelerating fractal
// image compression by multi-dimensional nearest neighbor search" (DCC 1995).
//
// The error of approximating a range by a domain depends on the distance between
// their mean-removed, unit-length pixel vectors, so the best domain is a nearest
// neighbor in that space. Domains are stored in a kd-tree over (at most 4 x 4)
// averaged vectors, and each range visits the most promising leaves first.
//
// `maxLeaves` limits the leaves of 16 domains compared per range block. Without a
// limit the search is exact.
std::unique_ptr<IDomainSearcher> createKdTreeSearcher(int maxLeaves = 128);

inline constexpr int kUnlimitedLeaves = std::numeric_limits<int>::max();

} // namespace fic
