#ifndef COSMOLIKE_SPECTRA_WRAPPER_COV_HPP
#define COSMOLIKE_SPECTRA_WRAPPER_COV_HPP

#include <carma.h>
#include <armadillo>
#include <pybind11/pybind11.h>

namespace cosmolike_interface {

// ---------------------------------------------------------------------------
// Armadillo notebook wrappers of the covariance components and matrices.
//
// The notebook bindings, python_components_cov.cpp and
// generic_interface_cov.cpp, copy each NumPy argument with
// notebook_input_cov: C-order, Fortran-order and sliced arrays are all
// accepted, and the caller's array is never modified. The wrappers in
// components_wrapper_cov.cpp and covariance_wrapper_cov.cpp check shapes
// and physical domains, copy into row-major C workspaces and call the
// shared covariance C routines, which own every integral, SIMD loop and
// OpenMP team. Results return as owning Armadillo objects that CARMA
// exports to NumPy; a dict or tuple groups several named results.
// The production interface (production_interface_cov.cpp,
// components_interface_cov.cpp, matrix_interface_cov.cpp) calls the same
// C routines on borrowed contiguous NumPy arrays instead.
//
// Axes are listed [first,second,...] in Armadillo index order, which is
// also the NumPy shape. Core units: distances and f_K in c/H0, wavenumbers
// in (c/H0)^-1, matter power in (c/H0)^3, angles in radians, solid angles
// in sr. White-noise powers are in steradians: 1/n for galaxy counts and
// sigma_e^2/n for shear, with n per steradian and sigma_e per ellipticity
// component. A steradian is dimensionless, so this noise adds directly to
// the dimensionless C_ell; n per arcmin^2 would be a unit error.
// ---------------------------------------------------------------------------

// All lens/source field-pair spectra on one radial rule (radial_inputs_cov,
// limber_spectra_cov, oneloop_bias_spectra_cov when include_oneloop,
// tatt_spectra_cov, apply_nonlimber_cov). Dict:
// spectra arma::Cube [nell,nfield,nfield] in the core C_ell convention;
// b_spectra with the same axes for TATT B, else None; geometry arma::Mat
// [4,nnode] (a, chi, f_K, dchi weight); windows arma::Cube
// [3,nfield,nnode] (density, lensing/magnification, signed NLA) in
// (c/H0)^-1; nlens and nsource. Lenses precede sources on field axes.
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
