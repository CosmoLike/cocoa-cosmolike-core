#include "rept_wrapper.hpp"

namespace cosmolike_interface {

// Notebook view of prepare_rept_interface (physics in rept.c).
//
// The dilation bounds stay at 1, so the true-k table has no AP margins:
// k is the log table of get_pk_table_size() nodes between the first and
// last requested k.
//
// A vector becomes a one-column matrix; nk below is the length of k.
//
//   key              shape     contents
//   k                [nk]      table wavenumbers [h/Mpc]
//   pcb              [nk, nz]  linear cold matter power [(Mpc/h)^3]
//   smooth           [nk, nz]  its no-wiggle part [(Mpc/h)^3]
//   growth_rate      [nk, nz]  f(k, z) = sqrt(P_theta / P_cb)
//   growth_squared   [nz]      D^2 relative to the anchor redshift
//   sigma8           [nz]      cold matter rms in 8 Mpc/h spheres
//   fsigma8          [nz]      velocity-divergence rms, same radius
//   full_moments     [nk, 31]  loop moments, full power; column r is
//                              moment row r of the rept.h table
//   smooth_moments   [nk, 31]  the same from the no-wiggle power
//   displacement     [1, 1]    BAO damping variance [(Mpc/h)^2]
std::map<std::string, arma::mat>
rept_spectra_wrapper(const arma::vec& redshifts,
                     const arma::vec& k_velocity_h,
                     const arma::mat& p_velocity,
                     const arma::vec& k_observed_h,
                     double spectral_index,
                     double rdrag_mpc)
{
  ReptAnchor anchor = prepare_rept_interface(
      redshifts, k_velocity_h, p_velocity, k_observed_h,
      spectral_index, rdrag_mpc);

  // std::move lets each arma::mat entry take over the anchor's buffer.
  // The arma::vec fields (k, growth_squared, sigma8, fsigma8) are copied
  // instead: Armadillo does not move a column buffer into a plain matrix.
  std::map<std::string, arma::mat> out;
  out["k"] = std::move(anchor.k);
  out["pcb"] = std::move(anchor.pcb);
  out["smooth"] = std::move(anchor.smooth);
  out["growth_rate"] = std::move(anchor.growth_rate);
  out["growth_squared"] = std::move(anchor.growth_squared);
  out["sigma8"] = std::move(anchor.sigma8);
  out["fsigma8"] = std::move(anchor.fsigma8);
  out["full_moments"] = std::move(anchor.full_moments);
  out["smooth_moments"] = std::move(anchor.smooth_moments);
  out["displacement"] =
      arma::mat(1, 1, arma::fill::value(anchor.displacement));
  return out;
}

} // namespace cosmolike_interface
