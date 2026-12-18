#ifndef COSMOLIKE_REPT_INTERFACE_HPP
#define COSMOLIKE_REPT_INTERFACE_HPP

// CARMA, the Armadillo-NumPy converter, must be included before
// Armadillo: it sets Armadillo's allocator to cnalloc (NumPy's allocator)
// so that Armadillo memory can be handed to NumPy arrays.
#include <carma.h>
#include <armadillo>
#include <tuple>

extern "C" void reset_pk_1loop(void);

namespace cosmolike_interface {

// Local sampling factors multiply the existing global accuracy boost.
// The angular factor multiplies the rule selected by integration_accuracy.
// Call initial_setup before setting accuracy; the global and PK setters
// may then be called in either order.
//
// These declarations live with the full-shape calculation; other projects
// need no new shared fields or methods to compile their current interfaces.
//
// The get_pk_*_size functions return the resolved node count of each grid
// (rept_interface.cpp); get_pk_mu_order returns the full angular order.
void reset_pk_accuracy();
void init_pk_accuracy(double pk_loop_accuracyboost,
                      double integration_accuracy_pk_mu,
                      double pk_input_accuracyboost = 1.0,
                      double pk_smooth_accuracyboost = 1.0,
                      double pk_norm_accuracyboost = 1.0,
                      double pk_table_accuracyboost = 1.0);
int get_pk_input_size();
int get_pk_smooth_size();
int get_pk_norm_size();
int get_pk_table_size();
int get_pk_loop_size();
int get_pk_mu_order();

// k is the contiguous axis in each native table. The spectral matrices
// have one column per tracer, and each moment table has 31 columns.
struct ReptAnchor {
  arma::vec k; // true wavenumbers including AP margins [h/Mpc]
  int first_observed = 0; // index of the first unpadded node
  int n_observed = 0; // number of unpadded nodes
  arma::mat pcb; // linear cold matter and baryon power [(Mpc/h)^3]
  arma::mat smooth; // power with acoustic oscillations removed [(Mpc/h)^3]
  arma::mat growth_rate; // velocity-to-density amplitude ratio f(k,z)
  arma::vec growth_squared; // D^2 = P_cb(1 h/Mpc, z)/P_cb(1 h/Mpc, z_anchor)
  arma::vec sigma8; // density rms in spheres of radius 8 Mpc/h
  arma::vec fsigma8; // velocity divergence rms at the same radius
  arma::mat full_moments; // 31 loop rows including acoustic oscillations
  arma::mat smooth_moments; // matching rows for smooth power
  double displacement = 0.0; // anchor displacement variance [(Mpc/h)^2]
};

// Prepare the REPT inputs at the current cosmology (the installed linear
// spectra in the cosmology struct).
//
// Parameters:
//   redshifts    = [nz] tracer redshifts, strictly increasing; the first
//                  is the anchor where the loops are computed
//   k_velocity_h = [nk_velocity] k of the velocity power, in h/Mpc
//   p_velocity   = [nz, nk_velocity] velocity-divergence power of cold
//                  dark matter plus baryons, in (Mpc/h)^3
//   k_observed_h = increasing observed k of the survey, in h/Mpc
//   spectral_index, rdrag_mpc = n_s and the drag sound horizon r_d in Mpc
//   min_dilation, max_dilation = bounds of the AP dilations over all
//                  tracers; they set the margins of the true-k table
//
// Returns the ReptAnchor above. Throws std::invalid_argument on invalid
// input and std::logic_error when the linear spectra are not installed.
// The FFT state of sigma8_rept and pt_rept_moments persists.
ReptAnchor prepare_rept_interface(const arma::vec& redshifts,
                                  const arma::vec& k_velocity_h,
                                  const arma::mat& p_velocity,
                                  const arma::vec& k_observed_h,
                                  double spectral_index,
                                  double rdrag_mpc,
                                  double min_dilation = 1.,
                                  double max_dilation = 1.);

// Production call: the projected REPT basis for every tracer, with one AP
// pair (qparallel[iz], qperp[iz]) per tracer. Other inputs as above.
//
// Returns (poles, sigma8, fsigma8):
//   poles   = cube (nk_observed, 19, 3*nz): row = observed k, column =
//             basis coefficient j (table in rept.h), slice 3*iz + l/2
//             for multipole l = 0, 2, 4. sum_j c_j poles(:, j, slice) is
//             the multipole in (Mpc/h)^3
//   sigma8  = [nz] cold matter rms in 8 Mpc/h spheres
//   fsigma8 = [nz] velocity-divergence rms at the same radius
std::tuple<arma::cube, arma::vec, arma::vec>
rept_power_templates_interface(const arma::vec& redshifts,
                               const arma::vec& k_velocity_h,
                               const arma::mat& p_velocity,
                               const arma::vec& k_observed_h,
                               const arma::vec& qparallel,
                               const arma::vec& qperp,
                               double spectral_index,
                               double rdrag_mpc);

} // namespace cosmolike_interface
#endif
