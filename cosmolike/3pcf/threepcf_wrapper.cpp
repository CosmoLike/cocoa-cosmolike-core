#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <spdlog/spdlog.h>
#include "threepcf_wrapper.hpp"
#include "threepcf_interface.hpp"
#include "threepcf.h"

namespace cosmolike_interface {

// ---------------------------------------------------------------------------
// threepcf_wrapper.cpp: notebook adapters for the aperture and xi
// kernels. Every integral, SIMD loop and OpenMP region stays in C;
// these functions validate, repack and call.
//
// Each wrapper bridges two storage orders: the C kernels read flat
// row-major buffers, where the last index changes fastest, while
// Armadillo stores its first index fastest. An explicit copy changes
// only the memory order: an entry such as (filter, component, triangle)
// or (row, ell) keeps that meaning on both sides.
//
// Cache invalidation:
// These wrappers keep no stored result and no mutable model state.
// Every call owns its converted inputs and its output, so a later call
// cannot replace values an earlier caller still holds.
// ---------------------------------------------------------------------------


// Prepare the finite triangle-bin aperture weights. The shared C kernel
// includes both mirrored triangle configurations and the final factor
// 1/4, so the two returned cubes contract directly with natural
// components; the caller applies no further factor.
aperture_weights_result_3pcf aperture_weights_cpp_3pcf(
    const arma::Col<double>& d2, // [nd2], side-bin centers in radians
    const arma::Col<double>& d3, // [nd3], side-bin centers in radians
    const arma::Col<double>& phi, // [nphi], opening-angle centers
    const double dlnd, // logarithmic side-bin width
    const double dphi, // opening-angle width in radians
    const arma::Mat<double>& filters // [nfilter,3], radii in radians
  )
{
  const int nd2 = count_3pcf(d2.n_elem, "d2");
  const int nd3 = count_3pcf(d3.n_elem, "d3");
  const int nphi = count_3pcf(phi.n_elem, "phi");
  const int nfilter = count_3pcf(filters.n_rows, "filter");

  // Validation: three radii per filter and finite entries.
  if (!(3 == filters.n_cols)) {
    spdlog::critical("3pcf notebook: filters must have three columns");
    std::exit(1);
  }
  if (!(d2.is_finite()
        && d3.is_finite()
        && phi.is_finite()
        && filters.is_finite())) {
    spdlog::critical("3pcf notebook: aperture inputs must be finite");
    std::exit(1);
  }

  // Physical domain: positive bin widths, side lengths and radii, and
  // opening angles strictly inside (0, pi).
  if (!(std::isfinite(dlnd)
        && 0.0 < dlnd
        && std::isfinite(dphi)
        && 0.0 < dphi)) {
    spdlog::critical("3pcf notebook: bin widths must be positive");
    std::exit(1);
  }
  if (!(0.0 < d2.min()
        && 0.0 < d3.min()
        && 0.0 < filters.min())) {
    spdlog::critical("3pcf notebook: side lengths and radii must be positive");
    std::exit(1);
  }
  if (!(0.0 < phi.min()
        && M_PI > phi.max())) {
    spdlog::critical("3pcf notebook: phi must lie strictly between zero and "
      "pi");
    std::exit(1);
  }

  // The C kernel counts triangles in an int, so nd2*nd3*nphi must not
  // exceed INT_MAX. Each test divides INT_MAX instead of multiplying,
  // so the check itself cannot overflow.
  if (!(nd2 <= INT_MAX/nd3)) {
    spdlog::critical("3pcf notebook: triangle count exceeds C int range");
    std::exit(1);
  }
  if (!(nd2*nd3 <= INT_MAX/nphi)) {
    spdlog::critical("3pcf notebook: triangle count exceeds C int range");
    std::exit(1);
  }

  const int ntriangle = nd2*nd3*nphi;

  const arma::Col<double> packed_filters = pack_matrix_3pcf(filters);
  const size_t filter_count = static_cast<size_t>(nfilter);
  const size_t triangle_count = static_cast<size_t>(ntriangle);
  const arma::uword nweight = checked_product_3pcf(
    {filter_count, 4, triangle_count});
  arma::Col<double> weights_real(nweight);
  arma::Col<double> weights_imag(nweight);

  aperture_weights_3pcf(nd2, nd3, nphi, nfilter, d2.memptr(), d3.memptr(),
      phi.memptr(), dlnd, dphi, packed_filters.memptr(),
      weights_real.memptr(), weights_imag.memptr());

  if (!(weights_real.is_finite()
        && weights_imag.is_finite())) {
    spdlog::critical("3pcf notebook: aperture weights are not finite");
    std::exit(1);
  }

  aperture_weights_result_3pcf result;
  result.real = unpack_cube_3pcf(weights_real, nfilter, 4, ntriangle);
  result.imag = unpack_cube_3pcf(weights_imag, nfilter, 4, ntriangle);
  return result;
}


// Contract prepared weights with natural components for several source
// triplets or model samples at once. The C routine takes the real part
// of the product weight*gamma without conjugating either factor, so the
// caller must pass both imaginary arrays: the real part of a complex
// product mixes them with the real parts. The output [sample,filter]
// holds one real aperture moment per sample and radius triplet.
arma::Mat<double> aperture_apply_cpp_3pcf(
    const arma::Cube<double>& weights_real, // [filter,4,triangle]
    const arma::Cube<double>& weights_imag, // matching imaginary weights
    const arma::Cube<double>& gamma_real, // [sample,4,triangle]
    const arma::Cube<double>& gamma_imag // matching imaginary components
  )
{
  const int nfilter = count_3pcf(weights_real.n_rows, "filter");
  const int ntriangle = count_3pcf(weights_real.n_slices, "triangle");
  const int nsample = count_3pcf(gamma_real.n_rows, "sample");

  // Validation: four natural components, matching real and imaginary
  // shapes on a common triangle axis, and finite entries.
  if (!(4 == weights_real.n_cols
        && 4 == gamma_real.n_cols)) {
    spdlog::critical("3pcf notebook: aperture cubes must have four natural "
      "components");
    std::exit(1);
  }
  if (!(arma::size(weights_real) == arma::size(weights_imag)
        && arma::size(gamma_real) == arma::size(gamma_imag)
        && gamma_real.n_slices == weights_real.n_slices)) {
    spdlog::critical("3pcf notebook: real/imaginary cube shapes and "
      "triangle counts must agree");
    std::exit(1);
  }

  if (!(weights_real.is_finite()
        && weights_imag.is_finite()
        && gamma_real.is_finite()
        && gamma_imag.is_finite())) {
    spdlog::critical("3pcf notebook: aperture cubes must be finite");
    std::exit(1);
  }

  const arma::Col<double> packed_wr = pack_cube_3pcf(weights_real);
  const arma::Col<double> packed_wi = pack_cube_3pcf(weights_imag);
  const arma::Col<double> packed_gr = pack_cube_3pcf(gamma_real);
  const arma::Col<double> packed_gi = pack_cube_3pcf(gamma_imag);
  const size_t sample_count = static_cast<size_t>(nsample);
  const size_t filter_count = static_cast<size_t>(nfilter);
  arma::Col<double> output(checked_product_3pcf(
    {sample_count, filter_count}));

  aperture_apply_3pcf(nfilter, ntriangle, nsample, packed_wr.memptr(),
      packed_wi.memptr(), packed_gr.memptr(), packed_gi.memptr(),
      output.memptr());

  if (!(output.is_finite())) {
    spdlog::critical("3pcf notebook: aperture result is not finite");
    std::exit(1);
  }

  return unpack_matrix_3pcf(output, nsample, nfilter);
}


// ---------------------------------------------------------------------------
// Notebook bin-averaged xi from E/B angular power spectra. The pybind
// layer (xi_binding in threepcf_interface.cpp) has already validated
// every shape and domain before this adapter runs, so the work here
// is the storage-order repack and the C call alone. J0 and J4 are
// Bessel functions of the first kind: xi+ is the J0 transform of
// C_ell^E + C_ell^B and xi- the J4 transform of C_ell^E - C_ell^B.
//
// Parameters:
//   ell, dell            - multipole nodes and their dell weights
//   theta                - separation nodes [row,separation], radians
//   theta_weight         - normalized bin weights, same shape
//   spectra_e, spectra_b - E- and B-mode signal power [row,ell]
//   sign                 - +1 selects xi+ (J0), -1 selects xi- (J4)
//
// Returns:
//   arma::Col of length nrow: the bin-averaged xi of each row
// ---------------------------------------------------------------------------
arma::Col<double> covariance_xi_cpp_3pcf(
  const arma::Col<double>& ell, // multipoles
  const arma::Col<double>& dell, // integration weights in dell
  const arma::Mat<double>& theta, // [row,separation] in radians
  const arma::Mat<double>& theta_weight, // normalized bin weights
  const arma::Mat<double>& spectra_e, // [row,ell] signal E power
  const arma::Mat<double>& spectra_b, // [row,ell] signal B power
  const arma::Col<int>& sign // +1 for xi+, -1 for xi-
)
{
  const size_t nrow = theta.n_rows;
  const size_t ntheta = theta.n_cols;
  const size_t nell = ell.n_elem;

  arma::Col<double> angles(checked_product_3pcf({nrow, ntheta}));
  arma::Col<double> weights(checked_product_3pcf({nrow, ntheta}));
  arma::Col<double> even(checked_product_3pcf({nrow, nell}));
  arma::Col<double> odd(checked_product_3pcf({nrow, nell}));

  // Packing changes memory order only. Each physical row keeps its
  // separation weights and E/B spectra together before entering C.
  for (size_t row=0; row<nrow; row++) {
    for (size_t point=0; point<ntheta; point++) {
      angles[row*ntheta+point] = theta(row, point);
      weights[row*ntheta+point] = theta_weight(row, point);
    }
    for (size_t point=0; point<nell; point++) {
      even[row*nell+point] = spectra_e(row, point);
      odd[row*nell+point] = spectra_b(row, point);
    }
  }

  arma::Col<double> result(nrow);
  covariance_xi_from_power_3pcf((int)nrow, (int)nell, (int)ntheta,
      ell.memptr(), dell.memptr(), angles.memptr(), weights.memptr(),
      even.memptr(), odd.memptr(), sign.memptr(), result.memptr());

  return result;
}

}
