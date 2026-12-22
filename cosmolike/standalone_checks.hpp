#ifndef COSMOLIKE_STANDALONE_CHECKS_HPP
#define COSMOLIKE_STANDALONE_CHECKS_HPP

#include "cosmolike/structs.h"
#include "cosmolike/IA.h"
#include "cosmolike/bias.h"
#include "cosmolike/pt_cfastpt.h"
#include <armadillo>
#include <cmath>
#include <climits>
#include <cstring>
#include <stdexcept>
#include <string>

namespace cosmolike_interface::standalone
{
inline void finite(double x, const char* name)
{
  if (!std::isfinite(x)) {
    throw std::invalid_argument(std::string(name) + " must be finite");
  }
}

inline void positive(double x, const char* name)
{
  finite(x, name);
  if (!(x > 0.0)) {
    throw std::invalid_argument(std::string(name) + " must be positive");
  }
}

inline void scale(double a)
{
  if (!(a > 0.0 && a <= 1.0) || !std::isfinite(1.0/a)) {
    throw std::invalid_argument("a must satisfy 0 < a <= 1");
  }
}

inline void wavenumber(double k)
{
  positive(k, "k");
  positive(k/cosmology.coverH0, "k in h/Mpc");
}

inline void accuracy()
{
  if (Ntable.N_a < 2 || !(limits.a_min > 0.0 && limits.a_min < 1.0)) {
    throw std::runtime_error("Call cosmolike_core.initialize() first");
  }
}

inline void distance()
{
  if (!cosmology.chi || Ntable.chi_nz < 3 ||
      !cosmology.chi_bucket || Ntable.chi_nbucket <= 0) {
    throw std::runtime_error("Install the distance table first");
  }
}

inline void growth()
{
  if (!cosmology.G || Ntable.G_nz < 2) {
    throw std::runtime_error("Install the growth table first");
  }
}

inline void linear_power()
{
  if (!cosmology.lnPL || Ntable.lnPL_nk < 2 || Ntable.lnPL_nz < 2) {
    throw std::runtime_error("Install the linear matter power table first");
  }
}

inline void power()
{
  if (std::strcmp(cosmology.pdelta_runmode, "linear") == 0) {
    linear_power();
  } else if (!cosmology.lnP || Ntable.lnP_nk < 2 || Ntable.lnP_nz < 2) {
    throw std::runtime_error("Install the nonlinear matter power table first");
  }
}

inline void matter_density()
{
  if (!(cosmology.Omega_m > 0.0) || !std::isfinite(cosmology.Omega_m)) {
    throw std::runtime_error("Install a cosmology with positive matter density first");
  }
}

inline void variance(double a, int field)
{
  accuracy();
  scale(a);
  if (a < limits.a_min) {
    throw std::invalid_argument("a is below the variance table's minimum scale factor");
  }
  if (field != 0 && field != 1) {
    throw std::invalid_argument("field must be 0 (total matter) or 1 (cold matter)");
  }
  linear_power();
  matter_density();
  if (field == 1 && !cosmology.lnPL_cb) {
    throw std::runtime_error("Install the linear cold-matter (cb) power table first");
  }
  if (cosmology.lnPL_cb &&
      !(cosmology.Omega_m > cosmology.Omega_nu)) {
    throw std::runtime_error("Cold-matter density must be positive");
  }
}

inline void source()
{
  if (Ntable.nz_fine_sampling_factor < 1 ||
      !redshift.shear_zdist_table || redshift.shear_nbin <= 0 ||
      redshift.shear_zdist_table_nbin != redshift.shear_nbin) {
    throw std::runtime_error("Install the source redshift sample first");
  }
}

inline void lens()
{
  if (Ntable.nz_fine_sampling_factor < 1 ||
      !redshift.clustering_zdist_table || redshift.clustering_nbin <= 0 ||
      redshift.clustering_zdist_table_nbin != redshift.clustering_nbin) {
    throw std::runtime_error("Install the lens redshift sample first");
  }
  for (int i = 0; i < redshift.clustering_nbin; ++i) {
    positive(nuisance.photoz[PHOTOZ_LENS][PHOTOZ_STRETCH][i],
             "lens photo-z stretch");
  }
}

inline void bin(int ni, int nbin)
{
  if (ni < 0 || ni >= nbin) {
    throw std::invalid_argument("Tomographic bin index is out of range");
  }
}

inline void ia_tables()
{
  if (nuisance.IA_code && !is_FPT_IA_from_python()) {
    throw std::runtime_error("Install the Python IA FAST-PT table first");
  }
}

inline void bias_terms()
{
  bool has_b2 = B2_FROM_B1 == like.galaxy_bias_model[GB_B2];
  bool needs_b2 = false;
  for (int i = 0; i < redshift.clustering_nbin; ++i) {
    has_b2 = has_b2 || 0.0 != nuisance.gb[GB_B2][i];
    needs_b2 = needs_b2 || 0.0 != nuisance.gb[GB_BK][i] ||
        (B3_PER_BIN == like.galaxy_bias_model[GB_B3NL] &&
         0.0 != nuisance.gb[GB_B3NL][i]);
  }
  if (!include_HOD_GX && needs_b2 && !has_b2) {
    throw std::invalid_argument("bK or b3 needs nonzero b2 in some bin");
  }
  if (!include_HOD_GX && has_b2 && nuisance.IA_code &&
      !is_FPT_bias_from_python()) {
    throw std::runtime_error("Install the Python bias FAST-PT table first");
  }
}

inline void hod()
{
  lens();
  variance(1.0, 1);
  for (int i = 0; i < redshift.clustering_nbin; ++i) {
    if (!(nuisance.hod[i][0] >= 10.0 && nuisance.hod[i][0] <= 16.0) ||
        !(nuisance.hod[i][1] > 0.0)) {
      throw std::runtime_error("Install HOD parameters for every lens bin first");
    }
  }
}

inline void projection()
{
  accuracy();
  matter_density();
  distance();
  growth();
  linear_power();
  power();
}

inline void multipoles(const arma::Col<double>& l)
{
  if (l.is_empty() || l.n_elem > INT_MAX || !l.is_finite() || l.min() <= 0.0) {
    throw std::invalid_argument("Multipoles must be nonempty, finite and positive");
  }
}

template<class Function>
arma::Col<double> evaluate(const arma::Col<double>& values, Function function)
{
  arma::Col<double> result(values.n_elem, arma::fill::none);
  // Evaluate serially: the first call to a C kernel can initialize a cache.
  for (arma::uword i = 0; i < values.n_elem; ++i) {
    result(i) = function(values(i));
  }
  return result;
}
}
#endif
