#ifndef __COSMOLIKE_HALO_WRAPPER_HPP
#define __COSMOLIKE_HALO_WRAPPER_HPP

#include <carma.h>
#include <armadillo>
#include <map>

// Python Binding
#include <pybind11/pybind11.h>
#include <pybind11/pytypes.h>


namespace cosmolike_interface
{

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Halo-model bindings (halo_model/halo.c), implemented in
// halo_model/halo_wrapper.cpp. The halo-model IA bindings are in
// halo_model/halo_ia_wrapper.hpp.
//
// halo.c computes the halo model: the halo mass function and halo bias
// (Tinker et al. 2010 fits by default; like.halo_model selects the
// alternatives), the halo concentration and density profile (NFW), the
// HOD galaxy counts, and the power spectra assembled from them.
//
// Its functions are plain C. This layer makes them callable from Python,
// so the project unit tests and notebooks can evaluate them one number
// at a time.
//
// One Python call travels
//
//   ci.p_gm(k, a, ni)                     (Python)
//     -> m.def("p_gm", ...)               (project interface.cpp)
//     -> p_gm_cpp(k, a, ni)               (this layer: checks the input,
//                                          loops over arrays)
//     -> p_gm(k, a, ni)                   (halo.c: reads a cached table)
//     -> on first use, or after a cache key changed: the table is
//        refilled (the halo-model mass integrals at every (a, ln k) node)
//
// Names: each function below is the C function's name plus _cpp, and
// its Python name is the C name itself (as for the scale-cut bindings):
// halo.c p_gm -> p_gm_cpp -> ci.p_gm.
//
// The existing survey interfaces bind the scalar halo readers directly.
// The standalone module also uses the validated diagnostic adapters below,
// which support scalar values and owning array inputs.
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Units: halo.c works in cosmolike code units, and this layer and the
// direct bindings pass them through unconverted (unlike the scale-cut
// wrappers, whose k is in (Mpc/h)^-1):
//
//   k      = wavenumber in (c/H0)^-1: k = k[h/Mpc] * coverH0, with
//            coverH0 = c/H0 = 2997.92458 Mpc/h
//   P      = power spectra in (c/H0)^3: P = P[(Mpc/h)^3] / coverH0^3
//   m, M   = halo mass in M_sun/h
//   rv     = halo radius in c/H0
//   ngal   = comoving galaxy number density in (c/H0)^-3
//
//   a      = scale factor; the mass-function parameters (fnu_params_at
//            in halo_model/halo_shared.h) abort outside 0 < a < 1, the
//            spectrum wrappers (p_gm_cpp, p_gg_cpp) abort outside
//            0 < a <= 1, and the HOD and spectrum readers (ngal, bgal,
//            p_gm, p_gg) return 0 outside their tabulated a ranges
//
//   ni, nj = lens (clustering) tomographic bins, counted from 0
//
// Dimensionless: u_nfw_c, conc, hb1nu, fnu, dlognudlogm, bias_norm, bgal.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Warm-up: halo.c's spectrum builders call halo_warmup before their
// OpenMP loops, so every lazily built table is built on one thread.
// Python calls arrive one at a time, so any lazy build a wrapper
// triggers is serial already.
//
// Threading: the array overloads loop serially over their inputs. The
// parallelism lives inside halo.c, in the table builders a first call
// triggers.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// HALO-MODEL POWER SPECTRA (cached 2D tables in (a, ln k))
//
// m = matter, g = galaxies. Scalar overloads return one value; array
// overloads batch over k at one a. Each wrapper exits on a nonfinite or
// nonpositive k, a scale factor outside 0 < a <= 1, or a bin outside
// [0, clustering_nbin).
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

double p_gm_cpp(
    const double k, // wavenumber [(c/H0)^-1]
    const double a, // scale factor
    const int ni    // galaxy redshift-bin index
  );

arma::Col<double> p_gm_cpp(
    const arma::Col<double> k, // wavenumber [(c/H0)^-1]
    const double a,            // scale factor
    const int ni               // galaxy redshift-bin index
  );

// -----------------------------------------------------------------------------

double p_gg_cpp(
    const double k, // wavenumber [(c/H0)^-1]
    const double a, // scale factor
    const int ni,   // first galaxy redshift-bin index
    const int nj    // second tracer redshift-bin index
  );

arma::Col<double> p_gg_cpp(
    const arma::Col<double> k, // wavenumber [(c/H0)^-1]
    const double a,            // scale factor
    const int ni,              // first galaxy redshift-bin index
    const int nj               // second tracer redshift-bin index
  );

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// HOD PARAMETER SETTERS
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// halo.c's built-in HOD table (Coupon et al. 2012) for lens bin ni;
// draws a new nuisance.random_galaxy_bias first
void set_HOD_cpp(const int ni);

// HOD parameters and galaxy concentration factor of lens bin ni (all
// finite; sigma_lgM and gc > 0)
void set_nuisance_hod_cpp(
    const int ni,                // lens-bin index
    const arma::Col<double> hod, // halo-occupation parameter vector for lens bin
    const double gc              // galaxy concentration parameter
  );


// Scalar halo diagnostics and owning array overloads.
// nu is peak height (dimensionless), m/M is halo mass [M_sun/h],
// k is [(c/H0)^-1]. Number density is [(c/H0)^-3].
double hb1nu_cpp(double nu, double a);
arma::Col<double> hb1nu_cpp(const arma::Col<double>& nu, double a);
double fnu_cpp(double nu, double a);
arma::Col<double> fnu_cpp(const arma::Col<double>& nu, double a);
double conc_cpp(double m, double a);
arma::Col<double> conc_cpp(const arma::Col<double>& m, double a);
double dlognudlogm_cpp(double M, double a);
arma::Col<double> dlognudlogm_cpp(const arma::Col<double>& M, double a);
double bias_norm_cpp(double a);
arma::Col<double> bias_norm_cpp(const arma::Col<double>& a);
double u_nfw_c_cpp(double c, double k, double m, double a);
arma::Col<double> u_nfw_c_cpp(double c, const arma::Col<double>& k, double m, double a);
arma::Col<double> u_nfw_c_cpp(double c, double k, const arma::Col<double>& m, double a);
double ngal_cpp(int ni, double a);
arma::Col<double> ngal_cpp(int ni, const arma::Col<double>& a);
double bgal_cpp(int ni, double a);
arma::Col<double> bgal_cpp(int ni, const arma::Col<double>& a);

}  // namespace cosmolike_interface
#endif // HEADER GUARD
