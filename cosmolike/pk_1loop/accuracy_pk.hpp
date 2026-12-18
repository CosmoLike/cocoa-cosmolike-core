#ifndef COSMOLIKE_PK_ACCURACY_HPP
#define COSMOLIKE_PK_ACCURACY_HPP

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

} // namespace cosmolike_interface
#endif
