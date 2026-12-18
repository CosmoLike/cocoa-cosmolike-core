#include "cosmolike/generic_interface.hpp"
#include "accuracy_pk.hpp"
#include "rept_interface.hpp"
#include "multipoles_pk.h"
#include "prepare_pk.h"
#include "pt_rept.h"
#include <cmath>
#include <stdexcept>
#include <limits>

namespace cosmolike_interface {

static arma::vec log_grid(double lo, double hi, int n)
{
  [[maybe_unused]] const ScopedSerialAlgebra serial_algebra;
  arma::vec k =
      arma::exp(arma::linspace<arma::vec>(std::log(lo), std::log(hi), n));
  k[0] = lo;
  k[n - 1] = hi;
  return k;
}

// The public provider interpolator uses a cubic in ln P versus ln k. Its
// two extra nodes on each side follow the secant through the endpoint pair.
// Smooth spectra cloned on the filter grid use the same padding rule.
static arma::vec log_power(const arma::vec& k,
                           const arma::vec& p,
                           const arma::vec& kout,
                           bool pad)
{
  [[maybe_unused]] const ScopedSerialAlgebra serial_algebra;
  if (!p.is_finite() || arma::any(p <= 0.)) {
    throw std::invalid_argument("REPT requires positive finite linear power");
  }
  // Log bases cancel from cubic interpolation and logarithmic slopes.
  const auto n = k.n_elem;
  arma::vec x = arma::log(k);
  arma::vec y = arma::log(p);
  if (pad) {
    arma::vec px(n + 4);
    arma::vec py(n + 4);
    px.subvec(2, n + 1) = x;
    py.subvec(2, n + 1) = y;
    px[0] = std::min(std::log(1e-7), x[0] + std::log1p(-1e-9));
    px[1] = 0.1 * x[0] + 0.9 * px[0];
    px[n + 3] = std::max(std::log(100.), x[n - 1] + std::log1p(1e-9));
    px[n + 2] = 0.1 * x[n - 1] + 0.9 * px[n + 3];
    const double left = (y[1] - y[0]) / (x[1] - x[0]);
    const double right = (y[n - 1] - y[n - 2]) / (x[n - 1] - x[n - 2]);
    for (int j = 0; j < 2; j++) {
      py[j] = y[0] + left * (px[j] - x[0]);
      py[n + 2 + j] = y[n - 1] + right * (px[n + 2 + j] - x[n - 1]);
    }
    x = std::move(px);
    y = std::move(py);
  }
  const arma::vec lx = arma::log(kout);
  arma::vec value(kout.n_elem);
  interpolate_rept_spline(x.n_elem, x.memptr(), y.memptr(), lx.n_elem,
                          lx.memptr(), value.memptr());
  return arma::exp(value);
}

ReptAnchor prepare_rept_interface(const arma::vec& redshifts,
                                  const arma::vec& k_velocity_h,
                                  const arma::mat& p_velocity,
                                  const arma::vec& k_observed_h,
                                  double spectral_index,
                                  double rdrag_mpc,
                                  double min_dilation,
                                  double max_dilation)
{
  if (!cosmology.lnPL || !cosmology.lnPL_cb || cosmology.lnPL_nk < 4
      || cosmology.lnPL_nz < 2) {
    throw std::logic_error(
        "Install the shared total and cb spectra before REPT");
  }
  if (!std::isfinite(min_dilation) || !std::isfinite(max_dilation)
      || min_dilation <= 0. || max_dilation <= 0.
      || min_dilation > max_dilation) {
    throw std::invalid_argument(
        "REPT requires finite positive AP dilation bounds in order");
  }
  const double h = cosmology.h0;
  const double ocb = cosmology.Omega_m - cosmology.Omega_nu;
  const double ob = cosmology.Omega_b;
  const arma::uword nz = redshifts.n_elem;
  if (!nz || !redshifts.is_finite() || !redshifts.is_sorted("strictascend")
      || redshifts[0] < 0. || !std::isfinite(spectral_index)
      || !std::isfinite(rdrag_mpc) || !(rdrag_mpc > 0)
      || !std::isfinite(h) || !std::isfinite(ocb) || !std::isfinite(ob)
      || !(h > 0 && ob > 0 && ocb > ob)) {
    throw std::invalid_argument(
        "REPT requires ordered tracer redshifts, positive densities "
        "and sound horizon");
  }
  if (k_observed_h.n_elem < 2 || !k_observed_h.is_finite()
      || !(k_observed_h[0] > 0.) || !k_observed_h.is_sorted("strictascend")
      || k_velocity_h.n_elem < 4 || !k_velocity_h.is_finite()
      || !(k_velocity_h[0] > 0.) || !k_velocity_h.is_sorted("strictascend")
      || p_velocity.n_cols != k_velocity_h.n_elem || p_velocity.n_rows != nz) {
    throw std::invalid_argument("REPT requires increasing positive k "
                                "and velocity power [nz,nk_velocity]");
  }
  // Both installed matter spectra share the log10(k) and z axes. Read
  // P_cb through the same core function used by the other Cocoa projects.
  const int nd = cosmology.lnPL_nk;
  const int nzgrid = cosmology.lnPL_nz;
  const double* zgrid = cosmology.lnPL[nd];
  if (redshifts[0] < zgrid[0] || redshifts[nz - 1] > zgrid[nzgrid - 1]) {
    throw std::invalid_argument(
        "REPT tracer redshift outside installed density grid");
  }
  arma::vec kd(nd);
  for (int i = 0; i < nd; i++) {
    kd[i] = std::pow(10., cosmology.lnPL[i][nzgrid]);
  }
  const int nf = get_pk_smooth_size();
  const int nvar = get_pk_norm_size();
  const int ni = get_pk_input_size();
  const int nl = get_pk_loop_size();
  const int nobs = get_pk_table_size();
  // Use the fixed DESI fiducial k limits for the filter and top-hat.
  // The intermediate power grid covers the release band and a margin for
  // remapping the observed modes under an AP distortion.
  const arma::vec kfilter = log_grid(1e-7, 100., nf);
  const arma::vec knorm = log_grid(1e-7, 100., nvar);
  const double low = k_observed_h[0];
  const double high = k_observed_h[k_observed_h.n_elem - 1];
  const arma::vec kloop = log_grid(1e-4, 1e3, nl);
  const arma::vec kunit = {1.};
  const double units = std::pow(cosmology.coverH0, 3);
  ReptAnchor data;
  arma::vec observed = log_grid(low, high, nobs);
  const double step = (std::log(high) - std::log(low)) / (nobs - 1);
  // A cubic extrapolated over many fine cells amplifies tiny changes in
  // the tabulated loop moments. Extend true k one cell beyond every AP
  // query and retain the original observed grid for projection.
  const double left = max_dilation > 1.
      ? std::ceil(std::log(max_dilation) / step) + 1. : 0.;
  const double right = min_dilation < 1.
      ? std::ceil(-std::log(min_dilation) / step) + 1. : 0.;
  if (!(left + right <= std::numeric_limits<int>::max() - nobs)) {
    throw std::invalid_argument("REPT AP grid exceeds the table size limit");
  }
  data.first_observed = static_cast<int>(left);
  data.n_observed = nobs;
  const int nt = nobs + data.first_observed + static_cast<int>(right);
  data.k.set_size(nt);
  data.k.subvec(data.first_observed, data.first_observed + nobs - 1) = observed;
  for (int j = 1; j <= data.first_observed; j++) {
    data.k[data.first_observed - j] = low * std::exp(-j * step);
  }
  for (int j = 1; j <= static_cast<int>(right); j++) {
    data.k[data.first_observed + nobs - 1 + j] = high * std::exp(j * step);
  }
  if (data.k[0] < kloop[0] || data.k[nt - 1] > kloop[nl - 3]) {
    throw std::invalid_argument("REPT AP grid exceeds the FFTLog domain");
  }
  const arma::vec kin = log_grid(std::min({5e-4, low / 2, data.k[0]}),
                                 std::max({1., 2 * high, data.k[nt - 1]}), ni);
  data.pcb.set_size(nt, nz);
  data.smooth.set_size(nt, nz);
  data.growth_rate.set_size(nt, nz);
  data.growth_squared.set_size(nz);
  data.sigma8.set_size(nz);
  data.fsigma8.set_size(nz);
  for (arma::uword iz = 0; iz < nz; iz++) {
    const double a = 1. / (1. + redshifts[iz]);
    arma::vec pd(nd);
    for (int i = 0; i < nd; i++) {
      pd[i] = p_lin_cb(kd[i] * cosmology.coverH0, a) * units;
    }
    // The release combines CDM and baryon velocity transfer functions
    // before interpolating their auto spectrum. That P_theta_theta is the
    // input here; all raw spectra are expressed in (Mpc/h)^3.
    const arma::vec pt = p_velocity.row(iz).t();
    const arma::vec pf = log_power(kd, pd, kfilter, true);
    arma::vec smooth(nf);
    peakaverage_rept(nf, kfilter.memptr(), pf.memptr(), h, ocb, ob,
                     spectral_index, rdrag_mpc, smooth.memptr());
    const arma::vec pn = log_power(kfilter, smooth, kin, true);
    const arma::vec pi = log_power(kd, pd, kin, true);
    const arma::vec vi = log_power(k_velocity_h, pt, kin, true);
    data.pcb.col(iz) = log_power(kin, pi, data.k, false);
    data.smooth.col(iz) = log_power(kin, pn, data.k, false);
    data.growth_rate.col(iz) =
        arma::sqrt(log_power(kin, vi, data.k, false) / data.pcb.col(iz));
    data.growth_squared[iz] = log_power(kin, pi, kunit, false)[0];
    const arma::vec dn = (nvar == nf) ? pf : log_power(kd, pd, knorm, true);
    const arma::vec vn = log_power(k_velocity_h, pt, knorm, true);
    data.sigma8[iz] = sigma8_rept(nvar, dn.memptr());
    data.fsigma8[iz] = sigma8_rept(nvar, vn.memptr());
    if (iz == 0) {
      // EPT uses a natural P(ln k) spline for the exterior tree subtraction
      // and loop continuation. Projection uses the separate log-log cubic.
      arma::vec pl(nl);
      arma::vec sn(nl);
      arma::vec pe(nt);
      arma::vec se(nt);
      continue_rept_power(ni, kin.memptr(), pi.memptr(), nl, kloop.memptr(),
                          pl.memptr());
      continue_rept_power(ni, kin.memptr(), pn.memptr(), nl, kloop.memptr(),
                          sn.memptr());
      continue_rept_power(ni, kin.memptr(), pi.memptr(), nt, data.k.memptr(),
                          pe.memptr());
      continue_rept_power(ni, kin.memptr(), pn.memptr(), nt, data.k.memptr(),
                          se.memptr());
      data.full_moments.set_size(nt, REPT_LOOP_MOMENTS);
      data.smooth_moments.set_size(nt, REPT_LOOP_MOMENTS);
      pt_rept_moments(nl, kloop[0], kloop[nl - 1], pl.memptr(), sn.memptr(), nt,
                      data.k.memptr(), pe.memptr(), se.memptr(), 20., 110.,
                      data.full_moments.memptr(), data.smooth_moments.memptr(),
                      &data.displacement);
    }
  }
  // One-loop moments evolve with D^4 and the BAO displacement with D^2.
  // The release defines D^2 by P_cb(k=1,z) relative to the first tracer.
  data.growth_squared /= data.growth_squared[0];
  return data;
}

std::tuple<arma::cube, arma::vec, arma::vec>
rept_power_templates_interface(const arma::vec& redshifts,
                               const arma::vec& k_velocity_h,
                               const arma::mat& p_velocity,
                               const arma::vec& k_observed_h,
                               const arma::vec& qparallel,
                               const arma::vec& qperp,
                               double spectral_index,
                               double rdrag_mpc)
{
  const auto nz = redshifts.n_elem;
  if (!nz || qparallel.n_elem != nz || qperp.n_elem != nz || !qparallel.is_finite()
      || !qperp.is_finite() || arma::any(qparallel <= 0.)
      || arma::any(qperp <= 0.)) {
    throw std::invalid_argument(
        "REPT requires one positive AP pair per tracer");
  }
  auto data = prepare_rept_interface(redshifts, k_velocity_h, p_velocity,
                                     k_observed_h, spectral_index, rdrag_mpc,
                                     std::min(qparallel.min(), qperp.min()),
                                     std::max(qparallel.max(), qperp.max()));
  arma::cube poles(k_observed_h.n_elem, REPT_POWER_COLUMNS,
                   REPT_MULTIPOLES * nz);
  for (arma::uword iz = 0; iz < nz; iz++) {
    multipoles_rept_grid(data.k.n_elem, data.k.memptr(), data.full_moments.memptr(),
                    data.smooth_moments.memptr(), data.pcb.colptr(iz),
                    data.smooth.colptr(iz), data.growth_rate.colptr(iz),
                    data.growth_squared[iz], data.displacement, qparallel[iz],
                    qperp[iz], get_pk_mu_order() / 2, k_observed_h.n_elem,
                    k_observed_h.memptr(), poles.slice_memptr(3 * iz),
                    data.first_observed, data.n_observed);
  }
  return {std::move(poles), std::move(data.sigma8), std::move(data.fsigma8)};
}

} // namespace cosmolike_interface
