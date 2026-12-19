#ifndef COSMOLIKE_COSMO2D_SCUTS_WRAPPER_HPP
#define COSMOLIKE_COSMO2D_SCUTS_WRAPPER_HPP

#include <carma.h>
#include <armadillo>

// Python Binding
#include <pybind11/pybind11.h>
#include <pybind11/pytypes.h>

namespace cosmolike_interface
{

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Scale-cut tools, implemented in cosmo2D_scuts_wrapper.cpp. The
// response-fraction diagnostics (2011.06469 eq 17), per observable X
// in {xi_pm (real space); C_ss (Fourier space)}:
//
//   dlnX/dlnk  = (dX/dlnk)/X, the log-response of X to the power at
//                wavenumber k - where the signal comes from
//
//   RF(kmax)   = S(kmax)/S(k_hi), with S(K) the integral of
//                |dlnX/dlnk| dlnk from the bottom of the tabulated
//                k range up to K and k_hi that range's upper end
//                (RF = response function): the fraction of the
//                response below kmax - the scale-cut statistic,
//                rising from 0 to 1
//
// Scalar overloads = point diagnostics (full batch cost per call);
// array overloads = the batch tools.
//
// The file also exports the UV-fraction scale-cut family
// (arXiv:2603.13031): the k-window spectra and scale-cut dictionaries
// of C_gg, C_ss, C_gs and w_gg, declared from C_gg_kwindow_tomo_cpp
// on. The CMB-lensing tools (w_ks, C_ks) are declared in
// cmb_data_vector/cosmo2D_scuts_wrapper_cmb.hpp.
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// dlnxi_pm/dlnk at one k / at many k (real space, all pairs and bins)
pybind11::tuple dlnxi_dlnk_pm_tomo_limber_cpp(const double k);

pybind11::tuple dlnxi_dlnk_pm_tomo_limber_cpp(const arma::Col<double> k);

// ---------------------------------------------------------------------------

// RF of xi_pm at one (kmax, theta, pair) / on a kmax grid
pybind11::tuple RF_xi_tomo_limber_cpp(
    const double k, // upper wavenumber [h/Mpc]
    const int nt,   // angular-bin index
    const int ni,   // first source-bin index
    const int nj    // second source-bin index
  );

pybind11::tuple RF_xi_tomo_limber_cpp(const arma::Col<double> k);

// ---------------------------------------------------------------------------

// dlnC_ss/dlnk at one (k, l, pair) / on a (k, l) grid (EE, BB tuple)
pybind11::tuple dlnC_ss_dlnk_tomo_limber_cpp(
    const double k, // wavenumber [h/Mpc]
    const double l, // angular multipole
    const int ni,   // first source-bin index
    const int nj    // second source-bin index
  );

pybind11::tuple dlnC_ss_dlnk_tomo_limber_cpp(
    const arma::Col<double> k, // wavenumber grid [h/Mpc]
    const arma::Col<double> l  // angular multipole grid
  );

// ---------------------------------------------------------------------------

// RF of C_ss at one (kmax, l, pair) / on a (kmax, l) grid (EE, BB)
pybind11::tuple RF_C_ss_tomo_limber_cpp(
    const double k, // wavenumber [h/Mpc]
    const double l, // angular multipole
    const int ni,   // first source-bin index
    const int nj    // second source-bin index
  );

pybind11::tuple RF_C_ss_tomo_limber_cpp(
    const arma::Col<double> k, // wavenumber [h/Mpc]
    const arma::Col<double> l  // angular multipole
  );

// ---------------------------------------------------------------------------

// the Fourier gg spectra (autos, pairs) at the data-vector band centers
// with the k window of the UV-fraction scale cuts (arXiv:2603.13031):
// IR (keep_ir = 1) or UV part at kmax (h/Mpc at z = 0), the full
// spectra for kmax <= 0
pybind11::tuple C_gg_kwindow_tomo_cpp(
    const double kmax, // window boundary [h/Mpc] at z = 0
    const int keep_ir  // 1: below kmax; 0: above kmax
  );

// the white-noise correction the low-rank IR spectra receive at kmax,
// returned alone (a diagnostic; C_gg_kwindow_tomo_cpp applies it; the
// engine is C_gg_kwindow_white_noise_ells in
// nonlimber/cosmo2D_nonlimber_svd.c)
pybind11::tuple C_gg_kwindow_white_noise_cpp(
    const double kmax
  );

// UV-fraction scale cuts (arXiv:2603.13031) of the Fourier gg spectra
// (autos, then cross pairs) at the data-vector band centers, on an
// ascending kmax grid (h/Mpc at z = 0): dict of lmax, mask, UV
// fractions and spectra
pybind11::dict gg_scale_cuts_tomo_cpp(
    const arma::Col<double> kmax, // ascending boundaries [h/Mpc] at z = 0
    const double alpha            // largest allowed UV response fraction
  );

// the Fourier gg spectra (autos, pairs) with the k window, as
// C_gg_kwindow_tomo_cpp, at caller-given multipoles instead of the
// data-vector band centers (the real-space projects have none)
pybind11::tuple C_gg_kwindow_tomo_ells_cpp(
    const double kmax,            // window boundary [h/Mpc] at z = 0
    const int keep_ir,            // select power below the boundary
    const arma::Col<double> ells  // requested angular multipoles
  );

// the Fourier cosmic-shear EE spectra at the data-vector band centers
// with the k window of the UV-fraction scale cuts: IR (keep_ir = 1) or
// UV part at kmax (h/Mpc at z = 0), the full spectra for kmax <= 0;
// (shear_Npowerspectra, nell)
arma::Mat<double> C_ss_kwindow_tomo_cpp(
    const double kmax, // window boundary [h/Mpc] at z = 0
    const int keep_ir  // 1: below kmax; 0: above kmax
  );

// the Fourier galaxy-galaxy lensing spectra at the data-vector band
// centers with the k window (Limber or FKEM, as
// like.adopt_limber[LIMBER_GS] selects); (ggl_Npowerspectra, nell)
arma::Mat<double> C_gs_kwindow_tomo_cpp(
    const double kmax, // window boundary [h/Mpc] at z = 0
    const int keep_ir  // 1: below kmax; 0: above kmax
  );

// UV-fraction scale cuts (arXiv:2603.13031) of the Fourier cosmic-shear
// spectra at the data-vector band centers, on an ascending kmax grid
// (h/Mpc at z = 0): dict of pairs, lmax, mask, UV fractions and spectra
pybind11::dict ss_scale_cuts_tomo_cpp(
    const arma::Col<double> kmax, // ascending boundaries [h/Mpc] at z = 0
    const double alpha            // largest allowed UV response fraction
  );

// UV-fraction scale cuts (arXiv:2603.13031) of the Fourier
// galaxy-galaxy lensing spectra at the data-vector band centers, on an
// ascending kmax grid (h/Mpc at z = 0): dict of pairs, lmax, mask, UV
// fractions and spectra
pybind11::dict gs_scale_cuts_tomo_cpp(
    const arma::Col<double> kmax, // ascending boundaries [h/Mpc] at z = 0
    const double alpha            // largest allowed UV response fraction
  );

// w(theta) of every lens bin with the k window of the UV-fraction scale
// cuts: IR (keep_ir = 1) or UV part at kmax (h/Mpc at z = 0), the full
// w(theta) for kmax <= 0; (clustering_nbin, Ntheta)
arma::Mat<double> w_gg_kwindow_tomo_cpp(
    const double kmax, // window boundary [h/Mpc] at z = 0
    const int keep_ir  // 1: below kmax; 0: above kmax
  );

// UV-fraction scale cuts (arXiv:2603.13031) of w(theta) per lens bin on
// an ascending kmax grid (h/Mpc at z = 0): dict of theta_min, mask, UV
// fractions and correlation functions
pybind11::dict w_gg_scale_cuts_tomo_cpp(
    const arma::Col<double> kmax, // ascending boundaries [h/Mpc] at z = 0
    const double alpha            // largest allowed UV response fraction
  );

// ---------------------------------------------------------------------------

}  // namespace cosmolike_interface
#endif // HEADER GUARD
