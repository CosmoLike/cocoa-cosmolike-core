#ifndef COSMOLIKE_DIMENSIONS_COV_HPP
#define COSMOLIKE_DIMENSIONS_COV_HPP
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <spdlog/spdlog.h>
namespace cosmolike_interface {

inline void require_quadrature_cov(const int nquad, const char* context)
{
  if (nquad != 64 && nquad != 96 && nquad != 128 && nquad != 256 &&
      nquad != 512 && nquad != 1024 && nquad != 2048 &&
      nquad != 4096 && nquad != 8192) {
    spdlog::critical("{}: unsupported quadrature rule", context);
    std::exit(1);
  }
}

inline void require_angle_edges_cov(const double* edges, const std::size_t count)
{
  if (count < 2 || edges[0] < 0.0 || edges[count-1] > M_PI) {
    spdlog::critical("angles_cov: need at least two angle edges inside [0,pi]");
    std::exit(1);
  }
  for (std::size_t edge=1; edge<count; edge++) {
    if (edges[edge] <= edges[edge-1]) {
      spdlog::critical("angles_cov: angle edges must increase strictly");
      std::exit(1);
    }
  }
}

inline void require_scale_edges_cov(const double* edges,
                                    const std::size_t count,
                                    const double a_min,
                                    const char* context)
{
  if (count < 2) {
    spdlog::critical("{}: a_edges needs at least two nodes", context);
    std::exit(1);
  }
  for (std::size_t edge=0; edge<count; edge++) {
    if (!std::isfinite(edges[edge]) || edges[edge] <= 0.0 ||
        edges[edge] >= 1.0 || (edge == 0 && edges[edge] < a_min) ||
        (edge > 0 && edges[edge] <= edges[edge-1])) {
      spdlog::critical("{}: a_edges must increase strictly inside (0,1)", context);
      std::exit(1);
    }
  }
}

inline void require_finite_shift_cov(const double* logk,
                                     const std::size_t count,
                                     const double shift,
                                     const char* context)
{
  for (std::size_t entry=0; entry<count; entry++) {
    if (!std::isfinite(logk[entry] + shift)) {
      spdlog::critical("{}: shifted log wavenumbers must be finite", context);
      std::exit(1);
    }
  }
}

inline void require_raw_mask_cov(const double* mask, const std::size_t count,
                                 const double area)
{
  if (count == 0 || !std::isfinite(area) || area <= 0.0 || area > 4.0*M_PI) {
    spdlog::critical("raw_mask_cov: area_sr must lie in (0,4*pi]");
    std::exit(1);
  }
  for (std::size_t ell=0; ell<count; ell++) {
    if (mask[ell] < 0.0) {
      spdlog::critical("raw_mask_cov: mask_cl must be nonnegative");
      std::exit(1);
    }
  }
  const double monopole = area*area/(4.0*M_PI);
  if (!(monopole > 0.0 && std::fabs(mask[0]/monopole-1.0) <= 1.e-8)) {
    spdlog::critical("raw_mask_cov: raw mask C0 must equal area_sr^2/(4*pi)");
    std::exit(1);
  }
}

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
