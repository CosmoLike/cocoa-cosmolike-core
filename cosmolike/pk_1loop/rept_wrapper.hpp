#ifndef COSMOLIKE_REPT_WRAPPER_HPP
#define COSMOLIKE_REPT_WRAPPER_HPP
#include "rept_interface.hpp"
#include <map>
#include <string>
namespace cosmolike_interface {
// Named notebook views of the physical inputs and the two anchor moment
// tables. The same native preparation supplies the sampled likelihood.
// The ten keys, their shapes and units are listed in rept_wrapper.cpp.
std::map<std::string, arma::mat>
rept_spectra_wrapper(const arma::vec& redshifts,
                     const arma::vec& k_velocity_h,
                     const arma::mat& p_velocity,
                     const arma::vec& k_observed_h,
                     double spectral_index,
                     double rdrag_mpc);
} // namespace cosmolike_interface
#endif
