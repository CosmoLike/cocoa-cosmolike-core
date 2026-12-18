#ifndef COSMOLIKE_COVARIANCE_WRAPPER_3PCF_HPP
#define COSMOLIKE_COVARIANCE_WRAPPER_3PCF_HPP

#include <carma.h>
#include <armadillo>
#include "threepcf_wrapper.hpp"
#include <map>
#include <string>
#include <utility>
#include <vector>
#include "covariance_physics_3pcf.h"

namespace cosmolike_interface {

// Notebook calculations own all numerical input buffers. Each Armadillo
// column below stores a flattened C-order array, so no implicit matrix
// transpose can swap source, mass, or Fourier axes. The physics model,
// which Python prepares and owns through a separate object, stays
// immutable here.
class covariance_request_cpp_3pcf {
 public:
  covariance_request_cpp_3pcf(
    // validated arrays and scalars copied into this owner
    const covariance_input_3pcf& input,
    int nsource // full source-bin count, including bins not selected
  );
  covariance_request_cpp_3pcf(
    const covariance_request_cpp_3pcf& // copying this owner is disabled
  ) = delete;
  covariance_request_cpp_3pcf& operator=(
    const covariance_request_cpp_3pcf& // assigning this owner is disabled
  ) = delete;
  const covariance_input_3pcf& get() const;

 private:
  covariance_input_3pcf request;  // pointers into real/integer below
  std::map<std::string, arma::Col<double>> real; // owned real copies
  std::map<std::string, arma::Col<int>> integer; // owned integer copies
};

// Returns (mean, terms): mean[nrow], and a cube indexed
// (row, column, term) holding the six covariance families in the
// order covariance_physics_3pcf.h documents.
std::pair<arma::Col<double>, arma::Cube<double>> covariance_physical_cpp_3pcf(
  const physics_model_3pcf* model,          // immutable physical tables
  const covariance_request_cpp_3pcf& input  // owned covariance inputs
);

// Halo arrays keep C axis order: [redshift,mass], or
// [redshift,mass,k] for the NFW profile.
struct covariance_halo_tables_cpp_3pcf {
  explicit covariance_halo_tables_cpp_3pcf(size_t count, size_t nk_profile)
    : sigma2(count), dndm(count), bias(count), concentration(count),
      profile(count*nk_profile) {}
  arma::Col<double> sigma2;
  arma::Col<double> dndm;
  arma::Col<double> bias;
  arma::Col<double> concentration;
  arma::Col<double> profile;
};

covariance_halo_tables_cpp_3pcf covariance_halos_cpp_3pcf(
  const physics_model_3pcf* model,          // read-only cosmology
  const covariance_request_cpp_3pcf& input, // owned halo quadratures
  const arma::Col<double>& z,               // redshift grid
  const arma::Col<double>& k_profile        // profile wavenumbers, h/Mpc
);

}
#endif
