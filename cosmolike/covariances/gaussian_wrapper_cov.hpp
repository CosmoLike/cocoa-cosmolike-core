#ifndef COSMOLIKE_GAUSSIAN_WRAPPER_COV_HPP
#define COSMOLIKE_GAUSSIAN_WRAPPER_COV_HPP

#include <pybind11/pybind11.h>

// Registration needs only the type names. The forward declarations below
// name the Armadillo types without their definitions, like a C
// "struct name;" line.
//
// The wrapper implementation includes CARMA before Armadillo to define
// the array conversions.
namespace arma {
template<typename eT> class Col;
template<typename eT> class Mat;
template<typename eT> class Cube;
}

namespace cosmolike_interface {

// Register the notebook functions on the project module.
void bind_covariance_gaussian_notebook(pybind11::module_& module);

// GSL Gauss-Legendre rule on [-1,1]: arma::Mat [2,nquad], nodes in row 0
// and positive weights, summing to 2, in row 1.
arma::Mat<double> covariance_integration_rule_cpp(
    const int nquad // supported GSL rule size
  );

// out(i,j) = sum_node left(i,node) weight(node) right(j,node), computed by
// gaussian_project_cov: arma::Mat [nleft,nright], in the product units.
arma::Mat<double> covariance_project_cpp(
    const arma::Mat<double>& left,   // [nleft,nnode], left operators
    const arma::Mat<double>& right,  // [nright,nnode], right rows
    const arma::Col<double>& weight  // [nnode], common integration weights
  );

// Gaussian covariance of C_AB and C_CD at each multipole (gaussian_wick_cov)
//   [(C_AC+N_AC)(C_BD+N_BD) + (C_AD+N_AD)(C_BC+N_BC)] / ((2 ell+1) fsky):
// arma::Col [nell] at ell = ell_min, ell_min+1, ... . Without
// include_noise_noise the N*N products are omitted (real-space split).
arma::Col<double> covariance_gaussian_wick_cpp(
    const arma::Mat<double>& cross_spectra, // [4,nell], AC,BD,AD,BC signal
    const arma::Col<double>& cross_noise,   // [4], matching white noise, sr
    const int ell_min,              // first consecutive integer multipole
    const double fsky,              // survey area / (4*pi)
    const bool include_noise_noise  // retain the pure noise product
  );

// Bin-averaged full-sky estimator operators (realspace_operator_cov):
// arma::Cube [4,nbin,ell_max+1] for probes xi+, xi-, gamma_t, w, each
// entry (2 ell+1)/(4 pi) times the bin-averaged d^ell kernel. They act
// on unit-normalized observed-shear spectra and are dimensionless.
arma::Cube<double> covariance_realspace_operator_cpp(
    const arma::Col<double>& edges_rad, // angular-bin boundaries in radians
    const int ell_max,          // last integer multipole, inclusive
    const int nquad             // integration nodes per angular bin
  );

// Mode-weighted Fourier bands (bandpower_operator_cov): arma::Mat
// [nband,nell] with (2 ell+1)/N_band inside [first,last], zero elsewhere;
// column 0 is ell_min.
arma::Mat<double> covariance_bandpower_operator_cpp(
    const arma::Col<int>& first, // inclusive lower multipole of each band
    const arma::Col<int>& last,  // inclusive upper multipole
    const int ell_min,          // first multipole of the shared output grid
    const int nell             // number of consecutive output multipoles
  );

// Ordered-pair area of each angular bin for one common binary footprint
// (mask_pair_area_cov): arma::Col [nbin] in sr^2.
arma::Col<double> covariance_mask_pair_area_cpp(
    const arma::Col<double>& edges_rad,    // angular-bin edges in radians
    const arma::Col<double>& mask_cl,      // raw footprint spectrum, L=0 onward
    const double area_sr,          // footprint area, sr
    const arma::Mat<double>& scalar_kernel // [nbin,nmask], w operator rows
  );

// Complete real-space Gaussian matrix (gaussian_matrix_cov): arma::Mat
// [nobs*nbin,nobs*nbin], bin inside observable, both triangles filled.
// spectra carry the spin-operator convention on source legs; noise does not.
arma::Mat<double> covariance_gaussian_real_cpp(
    const arma::Cube<double>& spectra,   // [nell,nfield,nfield], signal
    const arma::Col<double>& noise,      // [nfield], white noise, sr
    const arma::Mat<int>& rows,          // [nobs,3], (probe,A,B)
    const arma::Cube<double>& operators, // [4,nbin,nell], probe kernels
    const int ell_min,                   // first multipole, >= 2
    const double area_sr,                // survey solid angle, sr
    const arma::Col<double>& pair_area_sr2, // [nbin], ordered pairs, sr^2
    const arma::Cube<double>& b_spectra  // like spectra, BB; empty: E only
  );

// Complete Fourier-band Gaussian matrix (gaussian_matrix_cov, all noise in
// the harmonic sum): arma::Mat [nobs*nband,nobs*nband], band inside
// observable. Bands average the core C_ell directly.
arma::Mat<double> covariance_gaussian_fourier_cpp(
    const arma::Cube<double>& spectra,   // [nell,nfield,nfield], signal
    const arma::Col<double>& noise,      // [nfield], white noise, sr
    const arma::Mat<int>& pairs,         // [nobs,2], (A,B)
    const arma::Mat<double>& operators,  // [nband,nell], band weights
    const int ell_min,                   // first multipole, >= 0
    const double area_sr                 // survey solid angle, sr
  );

// Pure real-space pair-count noise of two estimators in one angular bin
// (gaussian_noise_pair_cov): one dimensionless covariance entry.
double covariance_noise_pair_cpp(
    const int probe_left,       // xi+, xi-, gamma_t, w: 0,1,2,3
    const int probe_right,      // right estimator in the same convention
    const arma::Col<int>& fields,// [4], A,B,C,D global catalog indices
    const arma::Col<double>& noise_ab,  // [2], white noise of A and B, sr
    const double pair_area_sr2 // ordered-pair area of the bin, sr^2
  );

// Shared input checks of the notebook wrappers, defined in
// covariances/gaussian_wrapper_cov.cpp. Every check stops the process
// (critical + exit) on invalid input.
void vector_cov(
    const arma::Col<double>&, // input vector to check
    const char*               // name for error messages
  );
void matrix_cov(
    const arma::Mat<double>&, // input matrix to check
    const char*               // name for error messages
  );
void notebook_quadrature_cov(int);
void raw_mask_cov(
    const arma::Col<double>&, // raw mask spectrum
    double                    // footprint area [sr]
  );

}
#endif
