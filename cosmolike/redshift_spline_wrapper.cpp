#include "cosmolike/redshift_spline_wrapper.hpp"
#include "cosmolike/redshift_spline.h"
#include "cosmolike/cmb_data_vector/redshift_spline_cmb.h"
#include "cosmolike/cosmo3D.h"
#include "cosmolike/standalone_checks.hpp"

namespace cosmolike_interface
{
double zdistr_photoz_cpp(double z, int ni)
{
  standalone::finite(z, "z");
  standalone::source();
  standalone::bin(ni, redshift.shear_nbin);
  return nz_source_photoz(z, ni);
}

double pf_photoz_cpp(double z, int ni)
{
  standalone::finite(z, "z");
  standalone::lens();
  standalone::bin(ni, redshift.clustering_nbin);
  return nz_lens_photoz(z, ni);
}

double g_tomo_cpp(double a, int ni)
{
  standalone::scale(a);
  standalone::accuracy();
  standalone::distance();
  standalone::source();
  standalone::bin(ni, redshift.shear_nbin);
  return g_tomo(a, ni);
}

double g_cmb_cpp(double a)
{
  standalone::scale(a);
  standalone::distance();
  standalone::matter_density();
  if (a > 1.0/1091.0) {
    const double source_distance = f_K(chi(1.0/1091.0));
    if (!(source_distance > 0.0) || !std::isfinite(source_distance)) {
      throw std::runtime_error("Invalid CMB source-plane distance");
    }
  }
  return g_cmb(a);
}

arma::Col<double> zdistr_photoz_cpp(const arma::Col<double>& z, int ni)
{
  return standalone::evaluate(z, [ni](double value) {
    return zdistr_photoz_cpp(value, ni);
  });
}

arma::Col<double> pf_photoz_cpp(const arma::Col<double>& z, int ni)
{
  return standalone::evaluate(z, [ni](double value) {
    return pf_photoz_cpp(value, ni);
  });
}

arma::Col<double> g_tomo_cpp(const arma::Col<double>& a, int ni)
{
  return standalone::evaluate(a, [ni](double value) {
    return g_tomo_cpp(value, ni);
  });
}

arma::Col<double> g_cmb_cpp(const arma::Col<double>& a)
{
  return standalone::evaluate(a, [](double value) {
    return g_cmb_cpp(value);
  });
}

arma::Col<double> zmean_source_cpp()
{
  standalone::source();
  arma::Col<double> means(redshift.shear_nbin, arma::fill::none);
  for (int i = 0; i < redshift.shear_nbin; ++i) {
    means(i) = zmean_source(i);
  }
  return means;
}

arma::Col<double> zmean_lens_cpp()
{
  standalone::lens();
  arma::Col<double> means(redshift.clustering_nbin, arma::fill::none);
  zmean_all(means.memptr());
  if (!means.is_finite()) {
    throw std::invalid_argument("Lens bin has no finite mean at z >= 0");
  }
  return means;
}
}
