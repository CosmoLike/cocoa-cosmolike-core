#ifndef COSMOLIKE_NONGAUSSIAN_INTERFACE_COV_HPP
#define COSMOLIKE_NONGAUSSIAN_INTERFACE_COV_HPP

#include <pybind11/pybind11.h>

namespace cosmolike_interface {
// Register the non-Gaussian production functions on the covariance submodule.
void bind_production_nongaussian_cov(pybind11::module_& module);
void bind_production_nongaussian_matrices_cov(pybind11::module_& module);

}
#endif
