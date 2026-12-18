#ifndef COSMOLIKE_REPT_INTERFACE_HPP
#define COSMOLIKE_REPT_INTERFACE_HPP

// CARMA must precede Armadillo for cnalloc, as in DESI interface.cpp.
#include <carma.h>
#include <armadillo>
#include <tuple>

namespace cosmolike_interface {

// Local sampling factors multiply the existing global accuracy boost.
// The angular factor multiplies the rule selected by integration_accuracy.
// Call initial_setup before setting accuracy; the global and PK setters
// may then be called in either order.
// These declarations live with the full-shape calculation; other projects
// need no new shared fields or methods to compile their current interfaces.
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
  arma::vec k;
  int first_observed = 0;
  int n_observed = 0;
  arma::mat pcb;
  arma::mat smooth;
  arma::mat growth_rate;
  arma::vec growth_squared;
  arma::vec sigma8;
  arma::vec fsigma8;
  arma::mat full_moments;
  arma::mat smooth_moments;
  double displacement = 0.0;
};

ReptAnchor prepare_rept_interface(const arma::vec& redshifts,
                                  const arma::vec& k_velocity_h,
                                  const arma::mat& p_velocity,
                                  const arma::vec& k_observed_h,
                                  double spectral_index,
                                  double rdrag_mpc,
                                  double min_dilation = 1.,
                                  double max_dilation = 1.);

// Cube dimensions are (nk_observed,19,3*nz), with slice 3*z + ell_index.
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
