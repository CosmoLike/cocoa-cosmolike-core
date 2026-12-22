#ifndef COSMOLIKE_THREEPCF_WRAPPER_HPP
#define COSMOLIKE_THREEPCF_WRAPPER_HPP

#include "../interactive_failure.hpp"
#include <climits>
#include <cstdlib>
#include <spdlog/spdlog.h>
#include <carma.h>
#include <armadillo>

namespace cosmolike_interface {

// Register the copying notebook API without the production submodule.
void bind_threepcf_notebook(pybind11::module_& module);

// Convert an Armadillo axis length to the C int the kernels take,
// aborting when the length is zero or exceeds the int range.
inline int count_3pcf(
    const arma::uword count, // axis length passed to a C int argument
    const char* name // axis description for the error message
  )
{
  if (1 > count
      || INT_MAX < count) {
    fail_interactive("3pcf notebook: invalid {} count", name);
  }

  return static_cast<int>(count);
}


// Pack an Armadillo matrix into the row-major order C reads: C stores a
// matrix row together, so a [2,3] matrix maps entry (1,2) to flat
// offset 1*3+2 = 5. The returned column owns a contiguous copy; the C
// kernel never sees the caller's array or Armadillo's own layout.
template <typename Element>
arma::Col<Element> pack_matrix_3pcf(
    const arma::Mat<Element>& input // matrix with physical axes unchanged
  )
{
  arma::Col<Element> packed(input.n_elem);

  for (arma::uword row=0; row<input.n_rows; row++) {
    for (arma::uword column=0; column<input.n_cols; column++) {
      packed[row*input.n_cols+column] = input(row, column);
    }
  }

  return packed;
}


// Extend the same row-major rule to three axes: cell (first, second,
// third) lives at flat offset (first*ncols + second)*nslices + third.
inline arma::Col<double> pack_cube_3pcf(
    const arma::Cube<double>& input // [first,second,third] physical axes
  )
{
  arma::Col<double> packed(input.n_elem);

  for (arma::uword first=0; first<input.n_rows; first++) {
    for (arma::uword second=0; second<input.n_cols; second++) {
      for (arma::uword third=0; third<input.n_slices; third++) {
        const arma::uword offset =
            (first*input.n_cols+second)*input.n_slices+third;
        packed[offset] = input(first, second, third);
      }
    }
  }

  return packed;
}


// Reverse the storage-order conversion on a C result. The returned
// Armadillo object owns its values, including when CARMA, the
// NumPy-Armadillo bridge library, later exports it to Python.
inline arma::Mat<double> unpack_matrix_3pcf(
    const arma::Col<double>& packed, // row-major C output
    const int nrow, // first output axis
    const int ncolumn // second output axis
  )
{
  arma::Mat<double> output(nrow, ncolumn);

  for (int row=0; row<nrow; row++) {
    for (int column=0; column<ncolumn; column++) {
      const arma::uword offset = arma::uword(row)*ncolumn+column;
      output(row, column) = packed[offset];
    }
  }

  return output;
}


// Reverse pack_cube_3pcf's rule on a last-index-fastest C result.
inline arma::Cube<double> unpack_cube_3pcf(
    const arma::Col<double>& packed, // last-index-fastest C output
    const int nfirst, // first physical axis
    const int nsecond, // second physical axis
    const int nthird // third physical axis
  )
{
  arma::Cube<double> output(nfirst, nsecond, nthird);

  for (int first=0; first<nfirst; first++) {
    for (int second=0; second<nsecond; second++) {
      for (int third=0; third<nthird; third++) {
        const arma::uword offset =
            (arma::uword(first)*nsecond+second)*nthird+third;
        output(first, second, third) = packed[offset];
      }
    }
  }

  return output;
}


// Notebook adapters for the aperture and xi kernels. Each function
// receives Armadillo copies that the pybind layer makes from the
// caller's NumPy arrays, so no caller buffer ever reaches C.
//
// The wrappers validate those copies, repack them into the row-major
// order the C kernels read, and call the kernels. covariance_xi_cpp_3pcf
// skips validation: its pybind caller xi_binding has already checked
// every shape and domain. The wrappers install no cosmology and keep no
// state between calls. Every angle and aperture radius is in radians.
//
// The component axis of length four holds the natural components
// Gamma_0..Gamma_3 of the shear three-point function: the four complex
// correlators that differ by which of the three shears is conjugated
// (Gamma_0 none, Gamma_i the shear at vertex i; Schneider & Lombardi,
// arXiv:astro-ph/0207454). The arrays carry them split-complex: the
// real and imaginary parts travel as two separate real arrays.
struct aperture_weights_result_3pcf {
  arma::Cube<double> real; // [filter,component,triangle], real weights
  arma::Cube<double> imag; // same axes, imaginary weights
};

aperture_weights_result_3pcf aperture_weights_cpp_3pcf(
    const arma::Col<double>& d2, // [nd2], positive side-bin centers
    const arma::Col<double>& d3, // [nd3], positive side-bin centers
    const arma::Col<double>& phi, // [nphi], opening angles in (0,pi)
    double dlnd, // positive logarithmic side-bin width
    double dphi, // positive opening-angle-bin width
    const arma::Mat<double>& filters // [nfilter,3], aperture radii
  );

arma::Mat<double> aperture_apply_cpp_3pcf(
    const arma::Cube<double>& weights_real, // [filter,4,triangle]
    const arma::Cube<double>& weights_imag, // matching imaginary part
    const arma::Cube<double>& gamma_real, // [sample,4,triangle]
    const arma::Cube<double>& gamma_imag // matching imaginary part
  );

// Bin-averaged two-point mean; independent of covariance generation.
arma::Col<double> covariance_xi_cpp_3pcf(
  const arma::Col<double>& ell,          // multipole nodes
  const arma::Col<double>& dell,         // dell quadrature weights
  const arma::Mat<double>& theta,        // separations [row,node], radians
  const arma::Mat<double>& theta_weight, // normalized bin weights
  const arma::Mat<double>& spectra_e,    // E-mode power [row,ell]
  const arma::Mat<double>& spectra_b,    // B-mode power [row,ell]
  const arma::Col<int>& sign             // +1 for xi+, -1 for xi-
);

}
#endif
