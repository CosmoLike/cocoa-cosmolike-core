#include <algorithm>
#include <climits>
#include <memory>
#include <cstdlib>
#include <spdlog/spdlog.h>
#include "coupling_3pcf.h"
#include "fftlog_3pcf.h"
#include "transform_wrapper.hpp"

namespace cosmolike_interface {

// ---------------------------------------------------------------------------
// transform_wrapper.cpp: notebook adapters for the transform stage of the
// shear three-point pipeline - the angular coupling table, the
// double-Bessel FFTLog transform, the natural-component reconstruction
// and the prepared-grid aperture contraction.
//
// Each wrapper exists to bridge two storage orders. The C kernels read
// flat row-major buffers, where the last index changes fastest, while
// Armadillo stores its first index fastest. Every function here owns the
// Armadillo copies it receives from the pybind layer, packs them into
// explicit row-major work buffers, calls the same C routine the
// production path calls, and unpacks the row-major result. The physical
// meaning of each axis never changes; only the memory order does.
//
// Cache invalidation:
// Every result owns its values, so a later call cannot replace an earlier
// result. The prepared adapters borrow workspaces owned by explicit Python
// plan objects. A forward call replaces all input and coefficients; an
// inverse reuses only those coefficients and immutable preparation. The
// one-shot adapters construct and release their workspace within one call.
// ---------------------------------------------------------------------------


// ---------------------------------------------------------------------------
// Angular coupling table G_ML(psi). The C routine evaluates
//
//   G_ML(psi) = 4 pi integral_0^pi P_L(cos delta)
//               cos(2 beta_bar + M delta) d delta,
//
// where P_L is the Legendre polynomial of degree L, M is the angular
// Fourier mode, delta is the integration angle and beta_bar is the
// triangle phase that the coupling geometry fixes (coupling_3pcf.c
// derives it). The query variable psi is the opening angle
// arctan(ell2/ell1) in [0,pi/2]: it encodes the ratio of the two
// multipole legs, but it is itself an angle, not a ratio.
//
// npsi = 0 evaluates the exact finite Fourier sum at every query angle;
// npsi >= 2 builds a uniform table of that length and interpolates it
// linearly, which reproduces fastnc's tabulation convention (the
// reference table holds 200 nodes).
//
// Returns:
//   arma::Cube [mmax+1, lmax+1, nquery] of coupling values.
// ---------------------------------------------------------------------------
arma::Cube<double> coupling_cpp_3pcf(
    const arma::Col<double>& psi, // query angles
    const int lmax, // Legendre cutoff
    const int mmax, // Fourier cutoff
    const int npsi // interpolation grid length
  )
{
  // One guard covers three groups of requirements: the angle grid is
  // populated, counts within a C int and holds finite values; each
  // cutoff is nonnegative and leaves room for the +1 of its table axis;
  // and lmax + mmax stays within int, because the coupling's Fourier
  // sum reaches the combined harmonic M + L.
  if (!(0 < psi.n_elem && INT_MAX >= psi.n_elem
        && psi.is_finite() && 0 <= lmax && INT_MAX-1 > lmax
        && 0 <= mmax && INT_MAX-1 > mmax
        && lmax <= INT_MAX-1-mmax)) {
    spdlog::critical("3pcf transform wrapper: invalid coupling input");
    std::exit(1);
  }

  const arma::uword count = (arma::uword)(mmax+1)*(lmax+1)*psi.n_elem;
  arma::Col<double> packed(count);
  legendre_coupling_3pcf(lmax, mmax, static_cast<int>(psi.n_elem),
      psi.memptr(), npsi, packed.memptr());
  arma::Cube<double> result(mmax+1, lmax+1, psi.n_elem);

  // The C output is row-major, the rule pack_cube_3pcf spells out in
  // threepcf_wrapper.cpp: cell (mode, degree, query) lives at flat
  // offset (mode*(lmax+1) + degree)*nquery + query. This loop reads
  // each cell at that offset and writes it into the Armadillo cube,
  // which arranges the same entries in its own storage order.
  for (int mode=0; mode<=mmax; mode++) {
    for (int degree=0; degree<=lmax; degree++) {
      for (arma::uword query=0; query<psi.n_elem; query++) {
        result(mode, degree, query) =
            packed(((arma::uword)mode*(lmax+1)+degree)*psi.n_elem+query);
      }
    }
  }

  if (!(result.is_finite())) {
    spdlog::critical("3pcf transform wrapper: nonfinite coupling");
    std::exit(1);
  }

  return result;
}


// ---------------------------------------------------------------------------
// Double-Bessel transform of a tabulated integrand. The C workspace
// evaluates
//
//   g(theta1, theta2) = integral dln(ell1) dln(ell2) f(ell1, ell2)
//                       J_order1(ell1 theta1) J_order2(ell2 theta2),
//
// where J_n is the cylindrical Bessel function of the first kind and f
// arrives sampled on the logarithmic grid ell. FFTLog evaluates this
// integral as follows: the bias nu is a power-law tilt divided out of
// the integrand so the remaining integral on the logarithmic grid
// becomes a convolution, which the FFT turns into a product of
// coefficients. The constant xy fixes where the output grid lands,
// through theta = xy/ell on the reversed grid. The optional taper
// suppresses the highest log-frequency coefficients, damping the
// ringing that the FFT's periodic assumption causes; window enables it
// and window_width sets the suppressed fraction. A positive dlnt
// averages each output over the radial bin [theta, theta e^dlnt] with
// measure theta dtheta instead of returning point values.
//
// Returns:
//   arma::Mat [nell, nell] of g on the theta = xy/reversed(ell) grid.
// ---------------------------------------------------------------------------
arma::Mat<double> bessel_cpp_3pcf(
    const arma::Col<double>& ell, // logarithmic Fourier grid
    const arma::Mat<double>& integrand, // dln ell integrand
    const int order1, // first Bessel order
    const int order2, // second Bessel order
    const double nu1, // first bias
    const double nu2, // second bias
    const double xy, // grid alignment
    const double dlnt, // radial-bin width
    const int padding, // zero padding
    const bool window, // taper enabled
    const double window_width // taper fraction
  )
{
  // One guard covers three groups of requirements: the Fourier grid is
  // populated and counts within a C int; the integrand is square on
  // that grid and every value, grid included, is finite; and both
  // Bessel orders are nonnegative.
  if (!(0 < ell.n_elem && INT_MAX >= ell.n_elem
        && integrand.n_rows == ell.n_elem
        && integrand.n_cols == ell.n_elem && ell.is_finite()
        && integrand.is_finite() && 0 <= order1 && 0 <= order2)) {
    spdlog::critical("3pcf transform wrapper: invalid two-Bessel input");
    std::exit(1);
  }

  const int nell = static_cast<int>(ell.n_elem);

  // Create a one-shot workspace. The literal 1 is the worker count: one
  // scratch slice suffices because this helper fills, transforms and
  // frees the workspace within a single serial call.
  std::unique_ptr<fftlog_workspace_3pcf, decltype(&fftlog_destroy_3pcf)>
    work(fftlog_create_3pcf(nell, ell.memptr(),
      std::max(order1, order2), 1, nu1, nu2, xy, dlnt, padding, window,
      window_width), fftlog_destroy_3pcf);

  bessel_forward_cpp_3pcf(work.get(), nell, integrand);
  arma::Mat<double> result =
      bessel_inverse_cpp_3pcf(work.get(), nell, order1, order2);
  work.reset();
  return result;
}


// ---------------------------------------------------------------------------
// Replace a retained workspace's input and Fourier coefficients with
// a new integrand. Armadillo stores its first index fastest while
// the C buffer stores its second index fastest, so the loop writes
// cell (first, second) at the row-major offset first*nell + second;
// the physical axes never change, only the memory order. The copy
// covers every cell because an earlier inverse overwrites the
// workspace's input buffer with its own output, and nothing from
// that output may leak into the next forward transform.
//
// Returns nothing; the new coefficients live in the workspace.
// Refuses a null workspace, a grid shorter than two nodes, an
// integrand that is not [nell, nell] and any nonfinite value.
// ---------------------------------------------------------------------------
void bessel_forward_cpp_3pcf(
    fftlog_workspace_3pcf* work, // workspace owned by the caller
    const int nell, // physical grid length recorded by its owner
    const arma::Mat<double>& integrand // [nell,nell], notebook input
  )
{
  if (!(nullptr != work
        && 2 <= nell
        && integrand.n_rows == static_cast<arma::uword>(nell)
        && integrand.n_cols == static_cast<arma::uword>(nell)
        && integrand.is_finite())) {
    spdlog::critical("3pcf transform wrapper: invalid retained input");
    std::exit(1);
  }
  double* packed = fftlog_input_3pcf(work, 0);
  for (int first=0; first<nell; first++) {
    for (int second=0; second<nell; second++) {
      packed[(size_t)first*nell+second] = integrand(first, second);
    }
  }
  fftlog_forward_3pcf(work, 0);
}


// ---------------------------------------------------------------------------
// Evaluate the double-Bessel inverse of the latest forward
// coefficients for one pair of Bessel orders. The inverse overwrites
// the workspace's scratch and output buffers but preserves the
// forward coefficients, so repeated calls serve several order pairs
// from a single forward. The returned Armadillo matrix copies every
// value before another inverse can overwrite that output; its
// physical axes are [theta1, theta2], the same order as the
// row-major C result.
//
// Refuses a null workspace and a grid shorter than two nodes, and
// aborts on a nonfinite transform.
// ---------------------------------------------------------------------------
arma::Mat<double> bessel_inverse_cpp_3pcf(
    fftlog_workspace_3pcf* work, // workspace with a completed forward
    const int nell, // physical grid length recorded by its owner
    const int order1, // first cylindrical Bessel order
    const int order2 // second cylindrical Bessel order
  )
{
  if (!(nullptr != work
        && 2 <= nell)) {
    spdlog::critical("3pcf transform wrapper: invalid retained workspace");
    std::exit(1);
  }
  const double* output = fftlog_inverse_3pcf(work, 0, order1, order2);
  arma::Mat<double> result(nell, nell);
  for (int first=0; first<nell; first++) {
    for (int second=0; second<nell; second++) {
      result(first, second) = output[(size_t)first*nell+second];
    }
  }
  if (!(result.is_finite())) {
    spdlog::critical("3pcf transform wrapper: nonfinite transform");
    std::exit(1);
  }
  return result;
}


// ---------------------------------------------------------------------------
// Natural components from bispectrum multipoles, on a prepared plan.
// The input cube holds b_L, the Legendre coefficients in mu of the
// projected E-mode bispectrum; mu is the cosine in the triangle closure
// ell3^2 = ell1^2 + ell2^2 - 2 ell1 ell2 mu. The C transform turns them
// into the four natural components Gamma_0..Gamma_3 of the shear
// three-point function: the complex correlators that differ by which of
// the three shears is conjugated (Gamma_0 none, Gamma_i the shear at
// vertex i; Schneider & Lombardi, arXiv:astro-ph/0207454). The result
// travels split-complex: real and imaginary parts in two real cubes.
//
// The output pair axis has length ntheta*ntheta and packs the two
// radial bins (first, second) as first*ntheta + second; the caller
// splits it back into two axes.
// ---------------------------------------------------------------------------
natural_result_cpp_3pcf natural_cpp_3pcf(
    transform_plan_3pcf* plan, // prepared geometry
    const arma::Cube<double>& multipoles, // [L,nell,nell]
    const int ntheta, // count of radial bins the plan keeps
    const int nphi // output angular count
  )
{
  if (!(multipoles.is_finite())) {
    spdlog::critical("3pcf transform wrapper: nonfinite bispectrum multipoles");
    std::exit(1);
  }

  // Pack b_L into the row-major order the C transform reads: cell
  // (degree, first, second) lives at (degree*nell + first)*nell +
  // second, the rule pack_cube_3pcf spells out in threepcf_wrapper.cpp.
  arma::Col<double> packed(multipoles.n_elem);
  for (arma::uword degree=0; degree<multipoles.n_rows; degree++) {
    for (arma::uword first=0; first<multipoles.n_cols; first++) {
      for (arma::uword second=0; second<multipoles.n_slices; second++) {
        const arma::uword cell =
            (degree*multipoles.n_cols+first)*multipoles.n_slices+second;
        packed(cell) = multipoles(degree, first, second);
      }
    }
  }

  const arma::uword pairs = (arma::uword)ntheta*ntheta;
  const arma::uword triangles = pairs*nphi;
  arma::Col<double> real(4*triangles);
  arma::Col<double> imag(4*triangles);

  transform_natural_3pcf(plan, packed.memptr(), real.memptr(),
      imag.memptr());

  natural_result_cpp_3pcf result = {
    arma::Cube<double>(4, pairs, nphi),
    arma::Cube<double>(4, pairs, nphi)
  };

  // Unpack the row-major C output [4, ntheta*ntheta, nphi]: cell
  // (component, pair, angle) lives at (component*pairs + pair)*nphi +
  // angle, again pack_cube_3pcf's storage rule read in reverse.
  for (int component=0; 4 > component; component++) {
    for (arma::uword pair=0; pair<pairs; pair++) {
      for (int angle=0; angle<nphi; angle++) {
        const arma::uword cell = (component*pairs+pair)*nphi+angle;
        result.real(component, pair, angle) = real(cell);
        result.imag(component, pair, angle) = imag(cell);
      }
    }
  }

  if (!(result.real.is_finite()
        && result.imag.is_finite())) {
    spdlog::critical("3pcf transform wrapper: nonfinite natural components");
    std::exit(1);
  }

  return result;
}


// ---------------------------------------------------------------------------
// Aperture moments from a prepared physical grid. The plan reads fresh
// bispectrum multipoles from the grid, transforms them to natural
// components and contracts them with the caller's aperture weights, all
// inside the C engine; this wrapper only validates the weights and
// converts their storage order. The weight cubes carry the real and
// imaginary parts of the integration weights for the four natural
// components on every triangle bin.
// ---------------------------------------------------------------------------
arma::Col<double> aperture_grid_cpp_3pcf(
    // retained transform geometry and scratch owned by the caller
    transform_plan_3pcf* plan,
    const physics_grid_3pcf* grid, // immutable projected-bispectrum table
    const arma::Cube<double>& real, // real aperture weights [filter,4,triangle]
    const arma::Cube<double>& imag, // matching imaginary aperture weights
    const int ntriangle // triangle count expected by the retained plan
  )
{
  // One guard covers four groups of requirements: the plan and grid
  // exist; the filter axis is populated and counts within a C int; the
  // component axis holds the four natural components and the triangle
  // axis matches the plan the caller prepared; and the imaginary cube
  // matches the real cube in shape, with every value finite.
  if (!(plan && grid && 0 < real.n_rows
        && INT_MAX >= real.n_rows && 4 == real.n_cols && 0 < ntriangle
        && real.n_slices == static_cast<arma::uword>(ntriangle)
        && imag.n_rows == real.n_rows && imag.n_cols == real.n_cols
        && imag.n_slices == real.n_slices && real.is_finite()
        && imag.is_finite())) {
    spdlog::critical("3pcf transform wrapper: invalid notebook "
      "prepared-grid aperture weights");
    std::exit(1);
  }

  // The cubes are dense owned Armadillo copies, stored with the first
  // index fastest, while the C engine reads the last index fastest.
  // Pack the weights explicitly into the row-major order the C engine
  // reads - pack_cube_3pcf's rule in threepcf_wrapper.cpp - so the
  // identical C kernel serves both routes.
  arma::Col<double> packed_real(real.n_elem);
  arma::Col<double> packed_imag(imag.n_elem);
  for (arma::uword filter=0; filter<real.n_rows; filter++) {
    for (int component=0; 4 > component; component++) {
      for (int triangle=0; triangle<ntriangle; triangle++) {
        const arma::uword cell = (filter*4 + component)*ntriangle + triangle;
        packed_real(cell) = real(filter, component, triangle);
        packed_imag(cell) = imag(filter, component, triangle);
      }
    }
  }

  arma::Col<double> result(real.n_rows);
  transform_aperture_grid_3pcf(plan, grid, static_cast<int>(real.n_rows),
      packed_real.memptr(), packed_imag.memptr(), result.memptr());

  if (!(result.is_finite())) {
    spdlog::critical("3pcf transform wrapper: nonfinite aperture moment");
    std::exit(1);
  }

  return result;
}

}
