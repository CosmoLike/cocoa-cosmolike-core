#ifndef COSMOLIKE_GAUSSIAN_INTERFACE_COV_HPP
#define COSMOLIKE_GAUSSIAN_INTERFACE_COV_HPP

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <vector>

namespace cosmolike_interface {
// Register the Gaussian production functions on the covariance submodule.
void bind_production_gaussian_cov(pybind11::module_& module);
void bind_production_gaussian_matrices_cov(pybind11::module_& module);

// NumPy arrays that the production bindings borrow without conversion:
// C-contiguous (row-major) float64 and int32. "using X = Y;" is the C++
// form of "typedef Y X;".
using cov_array = pybind11::array_t<double, pybind11::array::c_style>;
using cov_int_array = pybind11::array_t<int, pybind11::array::c_style>;

// A typed argument can lose its NumPy mask before storage_cov sees it.
// Check the original object's dtype and layout using the same test as
// noconvert(), then borrow it without dropping the subclass.
template <typename T>
pybind11::array_t<T, pybind11::array::c_style> original_array_cov(
    const pybind11::object& supplied)
{
  using Array = pybind11::array_t<T, pybind11::array::c_style>;
  if (!Array::check_(supplied)) {
    throw pybind11::type_error(
        "Expected a C-contiguous NumPy array of the required dtype");
  }
  return pybind11::reinterpret_borrow<Array>(supplied);
}

// Shared input checks and row-address helpers of the production
// interfaces, defined in covariances/gaussian_interface_cov.cpp. Every
// check stops the process (critical + exit) on invalid input.
void storage_cov(
    const pybind11::array&, // NumPy input array
    const char*             // name for error messages
  );
void finite_cov(
    const cov_array&, // input values to check
    const char*       // name for error messages
  );
void vector_cov(
    const cov_array&, // input vector to check
    const char*       // name for error messages
  );
void matrix_cov(
    const cov_array&, // input matrix to check
    const char*       // name for error messages
  );
std::vector<const double*> input_rows_cov(const cov_array&);
std::vector<double*> output_rows_cov(cov_array&);
void quadrature_cov(int);
void raw_mask_cov(
    const cov_array&, // raw mask spectrum
    double            // footprint area [sr]
  );

}
#endif
