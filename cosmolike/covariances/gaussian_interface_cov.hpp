#ifndef COSMOLIKE_GAUSSIAN_INTERFACE_COV_HPP
#define COSMOLIKE_GAUSSIAN_INTERFACE_COV_HPP

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <vector>

namespace cosmolike_interface {
// Register the Gaussian components and matrices. The production
// functions receive the covariance submodule; the Armadillo notebook
// function receives the project module itself.
void bind_production_gaussian_cov(pybind11::module_& module);
void bind_production_gaussian_matrices_cov(pybind11::module_& module);
void bind_covariance_gaussian_notebook(pybind11::module_& module);

// NumPy arrays that the production bindings borrow without conversion:
// C-contiguous (row-major) float64 and int32.
using cov_array = pybind11::array_t<double, pybind11::array::c_style>;
using cov_int_array = pybind11::array_t<int, pybind11::array::c_style>;

// Shared input checks and row-address helpers of the production
// interfaces, defined in gaussian_interface_cov.cpp. Every check stops the
// process (critical + exit) on invalid input.
void finite_cov(const cov_array&, const char*);
void vector_cov(const cov_array&, const char*);
void matrix_cov(const cov_array&, const char*);
std::vector<const double*> input_rows_cov(const cov_array&);
std::vector<double*> output_rows_cov(cov_array&);
void quadrature_cov(int);
void raw_mask_cov(const cov_array&, double);

}
#endif
