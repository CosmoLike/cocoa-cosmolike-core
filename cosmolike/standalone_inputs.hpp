#ifndef COSMOLIKE_STANDALONE_INPUTS_HPP
#define COSMOLIKE_STANDALONE_INPUTS_HPP

#include <carma.h>
#include <armadillo>
#include <pybind11/numpy.h>
#include <string>
#include <cstring>

namespace cosmolike_interface
{
// NumPy handles strided input and conversion from ordinary Python sequences.
// The Armadillo result always owns its memory.
inline pybind11::array_t<double, pybind11::array::forcecast>
real_numeric_array(pybind11::handle input, const char* name)
{
  const auto raw = pybind11::array::ensure(input);
  if (!raw || std::string("biuf").find(raw.dtype().kind()) == std::string::npos) {
    throw pybind11::type_error(std::string(name) + " must contain real numeric values");
  }
  auto array = pybind11::array_t<double, pybind11::array::forcecast>::ensure(raw);
  if (!array) {
    throw pybind11::type_error(std::string(name) + " must be convertible to float64");
  }
  return array;
}

inline arma::Col<double> owned_column(pybind11::handle input, const char* name)
{
  auto array = real_numeric_array(input, name);
  if (array.ndim() != 1 || array.shape(0) == 0) {
    throw pybind11::value_error(std::string(name) + " must be a nonempty 1D array");
  }
  arma::Col<double> result(array.shape(0));
  const auto* data = reinterpret_cast<const char*>(array.data());
  for (pybind11::ssize_t i = 0; i < array.shape(0); ++i) {
    std::memcpy(&result(i), data + i*array.strides(0), sizeof(double));
  }
  if (!result.is_finite()) {
    throw pybind11::value_error(std::string(name) + " must contain finite values");
  }
  return result;
}

inline arma::Mat<double> owned_matrix(pybind11::handle input, const char* name)
{
  auto array = real_numeric_array(input, name);
  if (array.ndim() != 2) {
    throw pybind11::value_error(std::string(name) + " must be a 2D array");
  }
  arma::Mat<double> result(array.shape(0), array.shape(1));
  const auto* data = reinterpret_cast<const char*>(array.data());
  for (pybind11::ssize_t col = 0; col < array.shape(1); ++col) {
    for (pybind11::ssize_t row = 0; row < array.shape(0); ++row) {
      std::memcpy(&result(row, col),
          data + row*array.strides(0) + col*array.strides(1), sizeof(double));
    }
  }
  if (!result.is_finite()) {
    throw pybind11::value_error(std::string(name) + " must contain finite values");
  }
  return result;
}
}
#endif
