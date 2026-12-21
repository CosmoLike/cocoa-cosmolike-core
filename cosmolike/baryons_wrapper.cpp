#include "cosmolike/baryons_wrapper.hpp"
#include "cosmolike/standalone_checks.hpp"
#include "cosmolike/cosmo3D.h"

namespace cosmolike_interface
{
double baryon_ratio_cpp(double k, double a)
{
  standalone::wavenumber(k);
  standalone::scale(a);
  return PkRatio_baryons(k, a);
}

arma::Col<double> baryon_ratio_cpp(const arma::Col<double>& k, double a)
{
  return standalone::evaluate(k, [a](double value) {
    return baryon_ratio_cpp(value, a);
  });
}

arma::Col<double> baryon_ratio_cpp(double k, const arma::Col<double>& a)
{
  return standalone::evaluate(a, [k](double value) {
    return baryon_ratio_cpp(k, value);
  });
}

arma::Mat<double> baryon_ratio_cpp(const arma::Col<double>& k, const arma::Col<double>& a)
{
  arma::Mat<double> ratio(k.n_elem, a.n_elem, arma::fill::none);
  for (arma::uword i = 0; i < a.n_elem; ++i) {
    ratio.col(i) = baryon_ratio_cpp(k, a(i));
  }
  return ratio;
}
}
