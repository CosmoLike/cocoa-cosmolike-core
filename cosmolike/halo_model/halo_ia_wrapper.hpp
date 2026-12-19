#ifndef COSMOLIKE_HALO_MODEL_HALO_IA_WRAPPER_HPP
#define COSMOLIKE_HALO_MODEL_HALO_IA_WRAPPER_HPP
#include <carma.h>
#include <armadillo>
#include <pybind11/pytypes.h>

namespace cosmolike_interface
{
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// HALO-MODEL INTRINSIC ALIGNMENT (Fortuna et al. 2021; cached tables over
// the source a range, 0 outside it)
//
// ia_p1h_dI is signed with a_1h: the C_l cores of cosmo2D.c subtract it,
// P_dI^phys = -[f_rc C_1 P_delta f_2h + P_dI^1h]. Scalar overloads return
// one value; array overloads batch over k at one a. The IA wrappers
// abort for a outside (0, 1] and for a k that is not finite and positive.
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// red-central fraction f_rc(a) of the IA (source) sample (table in a)
double ia_f_red_central_cpp(const double a);

// -----------------------------------------------------------------------------

// f_2h(k) = exp[-(k/k_2h)^2], the window of the NLA 2-halo term
double ia_window_2h_cpp(const double k);

arma::Col<double> ia_window_2h_cpp(const arma::Col<double> k);

// -----------------------------------------------------------------------------

// P_dI^1h = a_1h(a) f_1h(k) S_dI(k, a), signed with a_1h
double ia_p1h_dI_cpp(
    const double k, // wavenumber [(c/H0)^-1]
    const double a  // scale factor
  );

arma::Col<double> ia_p1h_dI_cpp(
    const arma::Col<double> k, // wavenumber [(c/H0)^-1]
    const double a             // scale factor
  );

// -----------------------------------------------------------------------------

// P_II^1h = a_1h(a)^2 f_1h(k) S_II(k, a), >= 0
double ia_p1h_II_cpp(
    const double k, // wavenumber [(c/H0)^-1]
    const double a  // scale factor
  );

arma::Col<double> ia_p1h_II_cpp(
    const arma::Col<double> k, // wavenumber [(c/H0)^-1]
    const double a             // scale factor
  );

// halo-model IA parameters: a_1h, eta_1h, z_pivot; red-fraction sigmoids;
// IA-population HOD (halo_ia_wrapper.cpp header)
void set_nuisance_ia_halo_cpp(
    const arma::Col<double> ia_halo, // halo intrinsic-alignment parameters
    const arma::Col<double> ia_red,  // redshift-dependent alignment parameters
    const arma::Col<double> ia_hod   // halo-occupation alignment parameters
  );

// -----------------------------------------------------------------------------

}  // namespace cosmolike_interface
#endif
