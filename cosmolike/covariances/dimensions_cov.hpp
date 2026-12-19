#ifndef COSMOLIKE_DIMENSIONS_COV_HPP
#define COSMOLIKE_DIMENSIONS_COV_HPP
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <spdlog/spdlog.h>
namespace cosmolike_interface {
inline int checked_count_cov(const std::uint64_t count, const char* name)
{
  if (count > INT_MAX) {
    spdlog::critical("{}: dimension exceeds int range", name);
    std::exit(1);
  }
  return static_cast<int>(count);
}
}
#endif
