#ifndef COSMOLIKE_NOTEBOOK_BINDINGS_COV_HPP
#define COSMOLIKE_NOTEBOOK_BINDINGS_COV_HPP

#include <algorithm>
#include <climits>
#include <cstdint>
#include <type_traits>
#include <carma.h>
#include <armadillo>
#include <pybind11/numpy.h>
#include <cstdlib>
#include <spdlog/spdlog.h>

// Abort on invalid input like the data-vector layer: print through
// the shared logger, then end the process. No C++ exceptions.
namespace cosmolike_interface {
// ---------------------------------------------------------------------------
// Copy one NumPy argument into an owning Armadillo container.
//
// Armadillo is the C++ linear-algebra library of the notebook wrappers;
// pybind11 is the library that binds C++ functions to Python.
//
// Every notebook binding passes its array arguments through this function
// before it calls an Armadillo *_cpp wrapper. This is conversion only:
// notebook calculations never see Python buffer details.
//
// notebook_input_cov is a template: the compiler writes one copy of it for
// each container type that a binding names, for example
// notebook_input_cov<arma::Mat<double>>. Array selects the container:
// rank 1 gives arma::Col, rank 2 arma::Mat and rank 3 arma::Cube.
//
// 1. rank is the number of axes (NumPy ndim) that the wrapper expects;
//    another rank stops the process (critical + exit). The argument must
//    be a NumPy array: a Python list has neither ndim nor astype.
//
// 2. astype(dtype, order="F", copy=True) makes a private NumPy copy
//    with the container's element type: float64 for double, int32 for int.
//    Integer arrays require an integer dtype and every value within int32
//    range before conversion, including signed and unsigned 64-bit inputs.
//
//    Fortran order stores the first index fastest, exactly as Armadillo
//    does: matrix entry (i,j) sits at offset i + n_rows*j and cube entry
//    (i,j,k) at i + n_rows*j + n_rows*n_cols*k.
//
//    copy=True always copies, so the caller's array is never written, and
//    no container shares its memory (no aliasing). This holds for C-order,
//    Fortran-order, sliced (strided) and read-only arrays alike.
//
// 3. reinterpret_borrow views that same Python object as a pybind11
//    buffer, without copying. request() then returns its description
//    (data pointer, shape, element count).
//
//    request() uses the Python buffer protocol, the standard way a Python
//    object exposes its raw memory to C. The copy is contiguous, so its
//    elements are adjacent in storage order; owned keeps it alive until
//    this function returns.
//
// 4. std::copy_n copies those elements into an owning Armadillo object.
//
// CARMA, a small Armadillo-to-NumPy converter, also offers an input
// caster (an automatic NumPy-to-Armadillo conversion); it is deliberately
// not used. It can rearrange user arrays or keep a pointer into a
// temporary.
//
// Armadillo also stores small objects inside the object itself: up to 16
// elements for a matrix and 64 for a cube. The caster applies the matrix
// limit to cubes too, so a cube of 17 to 64 elements would get
// inconsistent memory ownership.
//
// A plain copy into an owning container avoids both problems; the extra
// copy is an accepted notebook cost.
// ---------------------------------------------------------------------------
template <typename Array>
Array notebook_input_cov(const pybind11::object& value, const int rank)
{
  namespace py = pybind11;
  if (py::isinstance(value, py::module_::import("numpy.ma").attr("MaskedArray"))) {
    spdlog::critical("notebook_input_cov: masked values are not supported");
    std::exit(1);
  }
  const py::object input = py::module_::import("numpy").attr("asarray")(value);
  if (py::cast<int>(input.attr("ndim")) != rank) {
    spdlog::critical("{}: covariance input has the wrong array rank",
      "notebook_input_cov");
    std::exit(1);
  }
  if constexpr (std::is_integral_v<typename Array::elem_type>) {
    const std::string kind = py::cast<std::string>(input.attr("dtype").attr("kind"));
    if (kind != "i" && kind != "u") {
      spdlog::critical("notebook_input_cov: indices require an integer dtype");
      std::exit(1);
    }
    const py::object lower = py::int_(INT_MIN);
    const py::object upper = py::int_(INT_MAX);
    for (const py::handle value : input.attr("flat")) {
      if (PyObject_RichCompareBool(value.ptr(), lower.ptr(), Py_LT) == 1
          || PyObject_RichCompareBool(value.ptr(), upper.ptr(), Py_GT) == 1) {
        spdlog::critical("notebook_input_cov: integer index exceeds int32 range");
        std::exit(1);
      }
    }
  }
  else {
    const std::string kind = py::cast<std::string>(input.attr("dtype").attr("kind"));
    if (kind != "f" && kind != "i" && kind != "u") {
      spdlog::critical("notebook_input_cov: values require real numeric dtype");
      std::exit(1);
    }
  }
  const pybind11::object owned = input.attr("astype")(
      pybind11::dtype::of<typename Array::elem_type>(),
      pybind11::arg("order") = "F", pybind11::arg("copy") = true);
  const pybind11::buffer_info buffer =
      pybind11::reinterpret_borrow<pybind11::buffer>(owned).request();

  if (buffer.ndim != rank || buffer.itemsize != sizeof(typename Array::elem_type)
      || (buffer.size > 0 && buffer.ptr == nullptr)) {
    spdlog::critical("notebook_input_cov: invalid converted buffer");
    std::exit(1);
  }
  // An axis with one element can have any stride. NumPy checks
  // contiguity using only axes that are actually traversed.
  const auto array = py::reinterpret_borrow<py::array>(owned);
  if (!(array.flags() & py::array::f_style)
      || (buffer.size && reinterpret_cast<std::uintptr_t>(buffer.ptr)
                             % alignof(typename Array::elem_type))) {
    spdlog::critical("notebook_input_cov: expected aligned Fortran storage");
    std::exit(1);
  }

  // Keep the physical axes unchanged. Storage order alone changes: a
  // matrix entry (i,j) or cube entry (i,j,k) retains its original meaning.
  //
  // if constexpr chooses the set_size call at compile time: each template
  // instantiation keeps only the branch valid for its container type.
  // arma::is_Cube<Array>::value is a compile-time true or false.
  Array output;
  if constexpr (arma::is_Cube<Array>::value) {
    output.set_size(buffer.shape[0], buffer.shape[1], buffer.shape[2]);
  } else if constexpr (arma::is_Col<Array>::value) {
    output.set_size(buffer.shape[0]);
  } else {
    output.set_size(buffer.shape[0], buffer.shape[1]);
  }

  // buffer.ptr is untyped (void*); static_cast gives it the element type,
  // as a C cast would.
  std::copy_n(static_cast<const typename Array::elem_type*>(buffer.ptr),
              buffer.size, output.memptr());
  return output;
}
}
#endif
