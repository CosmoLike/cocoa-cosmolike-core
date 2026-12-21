#ifndef COSMOLIKE_SPECTRA_WRAPPER_COV_HPP
#define COSMOLIKE_SPECTRA_WRAPPER_COV_HPP

#include <pybind11/pybind11.h>

// Registration needs only the type names. The forward declaration below
// names arma::Col without its definition, like a C "struct name;" line.
//
// The wrapper implementation includes CARMA before Armadillo to define
// the array conversions.
namespace arma {
template<typename eT> class Col;
}

namespace cosmolike_interface {

// Register the notebook functions on the project module.
void bind_covariance_spectra_notebook(pybind11::module_& module);

// ---------------------------------------------------------------------------
// Armadillo notebook wrappers of the covariance components and matrices.
//
// The notebook bindings in each *_wrapper_cov.cpp file copy NumPy
// inputs with notebook_input_cov into owning Armadillo containers. These
// wrappers check shapes and domains, copy into C workspaces, and call the
// shared covariance routines.
//
// CARMA (an Armadillo-to-NumPy converter) exports each result as a
// self-contained NumPy array, valid across later calls. Production
// interfaces read borrowed, contiguous NumPy inputs in place, without a
// copy.
//
// Axes are listed [first,second,...] in Armadillo index order, which is
// also the NumPy shape. Core units: distances and f_K in c/H0, wavenumbers
// in (c/H0)^-1, matter power in (c/H0)^3, angles in radians, solid angles
// in sr.
//
// White-noise powers are in steradians: 1/n for galaxy counts and
// sigma_e^2/n for shear, with n per steradian and sigma_e the shape
// dispersion per ellipticity component, sigma_component. Beware the
// symbol clash: gaussian_cov.c writes sigma_e^2 for the sum of both
// component variances, 2 sigma_component^2. A dispersion quoted in that
// two-component convention must be halved before it enters this noise.
//
// A steradian is dimensionless, so this noise adds directly to the
// dimensionless C_ell; n per arcmin^2 would be a unit error.
// ---------------------------------------------------------------------------

// All lens/source field-pair spectra on one radial rule (radial_inputs_cov,
// limber_spectra_cov, oneloop_bias_spectra_cov when include_oneloop,
// tatt_spectra_cov, apply_nonlimber_cov, and apply_svd_gg_cov when
// nonlimber_lowrank_rank > 0). Lenses precede sources on field axes.
//
// Returned dict:
//   spectra    arma::Cube [nell,nfield,nfield], core C_ell convention
//   b_spectra  the same axes for TATT B modes, else None
//   geometry   arma::Mat [4,nnode]: a, chi, f_K, dchi weight
//   windows    arma::Cube [3,nfield,nnode]: density,
//              lensing/magnification and signed NLA, in (c/H0)^-1
//   nlens, nsource  field counts
pybind11::dict covariance_limber_spectra_cpp(
    const arma::Col<double>& ell,     // [nell], multipoles >= 1
    const arma::Col<double>& a_edges, // [npanel+1], scale-factor panel edges
    const int nquad,        // Gauss-Legendre nodes per scale-factor panel
    const int nwindow,      // uniform-a lensing-efficiency samples
    const bool include_ia,  // NLA window; with TATT also its E and B terms
    const bool include_rsd, // include the lens redshift-distortion window
    const bool linear,     // 1: linear p_lin(k,a); 0: run-mode Pdelta(k,a)
    const int nonlimber_lmax, // gg/gs correction through this ell; 0 disables
    const int nonlimber_nchi, // logarithmic radial samples, 2^n+1
    const double nonlimber_chi_min, // positive near distance in c/H0
    const bool include_oneloop, // add the one-loop b2 and bs2 terms
    const int nonlimber_lowrank_rank // 0: FKEM; 1..16: SVD nonlinear gg
  );
}
#endif
